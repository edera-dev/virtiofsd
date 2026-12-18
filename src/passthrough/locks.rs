// Copyright 2026 Edera, Inc. All rights reserved.
// Use of this source code is governed by a BSD-style license that can be
// found in the LICENSE-BSD-3-Clause file.

//! Host locks for the locks a guest takes through FUSE, so that host processes and other guests
//! that share a directory see them.
//!
//! With `FUSE_POSIX_LOCKS` and `FUSE_FLOCK_LOCKS`, the guest kernel keeps no lock of its own and
//! sends every request here, so the host kernel settles conflicts between guest processes too.
//! Each guest lock owner holds one open file description of its own on each inode it locks: the
//! owner's POSIX or OFD locks are OFD locks on it, and its flock(2) is a flock on it. A file on a
//! read-only mount gets a private memfd instead of the file itself, so that a guest that sees a
//! file only through a read-only mount never blocks a host service that locks it, while its own
//! processes that lock it through that mount still exclude each other. A guest that waits for a
//! lock polls, so two guest processes that deadlock poll forever, where Linux would fail one of
//! them with `EDEADLK`.

use std::collections::hash_map::Entry;
use std::collections::{HashMap, HashSet};
use std::ffi::CStr;
use std::fs::File;
use std::io;
use std::os::unix::io::{AsRawFd, FromRawFd, RawFd};
use std::sync::Arc;

use super::guest_fd_limit::{GuestFdSemaphore, GuestFile};
use super::util::{fstatvfs, reopen_fd_through_proc};

// The limits below are per device, and one device serves one workload, so one process that
// uses them up refuses locks to the other processes of its workload.

/// Lock owners one device may hold at once, each a host descriptor that also counts against the
/// guest descriptor limit.
const MAX_LOCK_OWNERS: usize = 1024;

/// Pairs of an owner and a guest open file it locked through that one device may record at once,
/// so that a guest cannot grow the table with many open files for each owner.
const MAX_LOCK_HANDLES: usize = 8192;

/// Byte ranges the owners of one device may hold at once. Each is a lock record in the host
/// kernel, which charges no memory cgroup for it, so only this limit keeps a guest from growing
/// them without bound.
const MAX_LOCK_RANGES: usize = 4096;

/// The range limit for an unlock, which splitting a range can raise by one record. A refused
/// unlock leaves the host holding a lock the guest gave up, so unlocks get this much room above
/// the limit for new locks.
const MAX_UNLOCK_RANGES: usize = 2 * MAX_LOCK_RANGES;

/// The highest byte offset a lock can reach, the kernel's `OFFSET_MAX`.
const OFFSET_MAX: u64 = i64::MAX as u64;

/// (dev, ino) of a locked inode, and whether the guest reached it through a read-only mount, so
/// that a file on a read-only bind mount never shares an entry with the same file reached
/// through a writable path.
pub type InodeKey = (u64, u64, bool);

/// A guest lock request: a POSIX-family range, or a flock(2) over the whole file.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Lock {
    /// `F_RDLCK`, `F_WRLCK` or `F_UNLCK`.
    pub typ: i32,
    pub start: u64,
    /// The last byte, inclusive, as FUSE sends it.
    pub end: u64,
    pub flock: bool,
}

pub struct LockTable {
    inodes: HashMap<InodeKey, InodeLocks>,
    /// The inode of each guest open file that an owner locked through.
    handles: HashMap<u64, InodeKey>,
    owners: usize,
    ranges: usize,
    /// The entries of all `Owner.handles` sets.
    pairs: usize,
    /// Descriptions taken out of the table during the current request, for `Closed`.
    closing: Vec<GuestFile>,
    guest_fds: Arc<GuestFdSemaphore>,
    proc_self_fd: File,
}

struct InodeLocks {
    /// The private file whose locks stand in for those of a file on a read-only mount.
    shadow: Option<GuestFile>,
    owners: HashMap<u64, Owner>,
}

struct Owner {
    file: GuestFile,
    /// The description is open for writing. Only a write lock needs that, and a writable
    /// description makes a host `execve` of the file fail with `ETXTBSY`.
    writable: bool,
    ranges: Ranges,
    flock: bool,
    /// The guest open files the owner locked through. An OFD or flock owner is one open file,
    /// which the guest closes without an unlock, so its locks go when that file is released.
    handles: HashSet<u64>,
}

impl Owner {
    fn holds_nothing(&self) -> bool {
        self.ranges.0.is_empty() && !self.flock
    }
}

/// Lock descriptions taken out of the table, for the caller to close after it unlocks the table,
/// because a close on a network file system can wait for the server.
#[must_use]
#[derive(Default)]
pub struct Closed {
    _files: Vec<GuestFile>,
}

/// The ranges one owner holds, kept as the host kernel keeps them: sorted, disjoint, with
/// touching ranges of one type merged. Their number is the number of the owner's lock records in
/// the host kernel.
#[derive(Default)]
struct Ranges(Vec<(u64, u64, i32)>);

impl Ranges {
    /// The ranges after a request for `start..=end` of type `typ`, as `posix_lock_inode()`
    /// applies it.
    fn apply(&self, start: u64, end: u64, typ: i32) -> Ranges {
        let mut out = Vec::with_capacity(self.0.len() + 2);
        let (mut new_start, mut new_end) = (start, end);
        for &(s, e, t) in &self.0 {
            if typ != libc::F_UNLCK && t == typ && e + 1 >= start && s <= end + 1 {
                new_start = new_start.min(s);
                new_end = new_end.max(e);
                continue;
            }
            if e < start || s > end {
                out.push((s, e, t));
                continue;
            }
            if s < start {
                out.push((s, start - 1, t));
            }
            if e > end {
                out.push((end + 1, e, t));
            }
        }
        if typ != libc::F_UNLCK {
            out.push((new_start, new_end, typ));
        }
        out.sort_unstable_by_key(|&(s, _, _)| s);
        Ranges(out)
    }
}

impl LockTable {
    /// `proc_self_fd` is an open `/proc/self/fd`, to reopen guest files through.
    pub fn new(guest_fds: Arc<GuestFdSemaphore>, proc_self_fd: File) -> Self {
        LockTable {
            inodes: HashMap::new(),
            handles: HashMap::new(),
            owners: 0,
            ranges: 0,
            pairs: 0,
            closing: Vec::new(),
            guest_fds,
            proc_self_fd,
        }
    }

    /// Apply guest request `lock` for `owner` through `file`, the descriptor of guest open file
    /// `handle`, whose key is `inode`. A conflict fails at once, with `EAGAIN`, or with
    /// `EOPNOTSUPP` if `wait`, which makes the guest poll instead of waiting here.
    pub fn set(
        &mut self,
        file: &File,
        inode: InodeKey,
        handle: u64,
        owner: u64,
        lock: Lock,
        wait: bool,
    ) -> (io::Result<()>, Closed) {
        let result = match self.apply(file, inode, handle, owner, lock) {
            Err(e) if e.raw_os_error() == Some(libc::EAGAIN) && wait => {
                Err(io::Error::from_raw_os_error(libc::EOPNOTSUPP))
            }
            result => result,
        };
        (result, self.take_closed())
    }

    fn apply(
        &mut self,
        file: &File,
        inode: InodeKey,
        handle: u64,
        owner: u64,
        lock: Lock,
    ) -> io::Result<()> {
        check(lock)?;
        let inode = self.key_of(handle, inode);
        // An unlock records no handle, because it leaves the owner nothing that the release of
        // that handle must drop.
        if lock.typ == libc::F_UNLCK {
            return self.unlock(inode, owner, lock);
        }
        let recorded = self
            .inodes
            .get(&inode)
            .and_then(|locks| locks.owners.get(&owner))
            .is_some_and(|held| held.handles.contains(&handle));
        if !recorded && self.pairs >= MAX_LOCK_HANDLES {
            self.reap_empty_owners();
            if self.pairs >= MAX_LOCK_HANDLES {
                return Err(no_locks());
            }
        }
        let result = self.lock(file, inode, owner, lock);
        if let Some(held) = self
            .inodes
            .get_mut(&inode)
            .and_then(|locks| locks.owners.get_mut(&owner))
        {
            if held.handles.insert(handle) {
                self.pairs += 1;
            }
            self.handles.insert(handle, inode);
        }
        result
    }

    fn take_closed(&mut self) -> Closed {
        Closed {
            _files: std::mem::take(&mut self.closing),
        }
    }

    /// Take `owner` of `key` out of the table, its description into `closing`, and the inode
    /// entry too if no owner is left.
    fn remove_owner(&mut self, key: InodeKey, owner: u64) {
        let Some(inode) = self.inodes.get_mut(&key) else {
            return;
        };
        if let Some(held) = inode.owners.remove(&owner) {
            self.owners -= 1;
            self.ranges -= held.ranges.0.len();
            self.pairs -= held.handles.len();
            self.closing.push(held.file);
        }
        self.remove_inode_if_unowned(key);
    }

    /// The key that guest open file `handle` locked under before, if any, else `key`, so that a
    /// remount of the handle's mount cannot move its locks to another entry.
    fn key_of(&self, handle: u64, key: InodeKey) -> InodeKey {
        self.handles.get(&handle).copied().unwrap_or(key)
    }

    /// Apply unlock `lock` to the locks of `owner` on `key`'s inode through any mount, as an
    /// unlock through any of the owner's descriptors of a file does.
    fn unlock(&mut self, (dev, ino, _): InodeKey, owner: u64, lock: Lock) -> io::Result<()> {
        let writable = self.unlock_entry((dev, ino, false), owner, lock);
        let read_only = self.unlock_entry((dev, ino, true), owner, lock);
        writable.and(read_only)
    }

    fn unlock_entry(&mut self, key: InodeKey, owner: u64, lock: Lock) -> io::Result<()> {
        let Some(held) = self
            .inodes
            .get_mut(&key)
            .and_then(|inode| inode.owners.get_mut(&owner))
        else {
            return Ok(());
        };
        if lock.flock {
            flock(held.file.get_file(), libc::LOCK_UN)?;
            held.flock = false;
            return Ok(());
        }
        if held.ranges.0.is_empty() {
            return Ok(());
        }
        let ranges = held.ranges.apply(lock.start, lock.end, libc::F_UNLCK);
        if self.ranges - held.ranges.0.len() + ranges.0.len() > MAX_UNLOCK_RANGES {
            return Err(no_locks());
        }
        ofd_setlk(held.file.get_file(), libc::F_UNLCK, lock.start, lock.end)?;
        self.ranges = self.ranges - held.ranges.0.len() + ranges.0.len();
        held.ranges = ranges;
        // The description stays open even when the owner holds nothing, because SQLite unlocks
        // the whole file at the end of every transaction. The release of the owner's open
        // files, the reap at the owner limit, and the end of the session close it.
        Ok(())
    }

    fn lock(&mut self, file: &File, key: InodeKey, owner: u64, lock: Lock) -> io::Result<()> {
        let held = self
            .inodes
            .get(&key)
            .and_then(|inode| inode.owners.get(&owner));
        let ranges = (!lock.flock).then(|| {
            held.map_or(&Ranges::default(), |held| &held.ranges)
                .apply(lock.start, lock.end, lock.typ)
        });
        let held_len = held.map_or(0, |held| held.ranges.0.len());
        if let Some(ranges) = &ranges {
            if self.ranges - held_len + ranges.0.len() > MAX_LOCK_RANGES {
                return Err(no_locks());
            }
        }
        if held.is_none() && self.owners >= MAX_LOCK_OWNERS {
            self.reap_empty_owners();
            if self.owners >= MAX_LOCK_OWNERS {
                return Err(no_locks());
            }
        }
        let guest_writable = opened_for_writing(file)?;
        // As on the host, a POSIX write lock needs a file opened for writing, also when the
        // owner already has a writable description from another of its open files.
        if !lock.flock && lock.typ == libc::F_WRLCK && !guest_writable {
            return Err(io::Error::from_raw_os_error(libc::EBADF));
        }

        let inode = match self.inodes.entry(key) {
            Entry::Occupied(entry) => entry.into_mut(),
            Entry::Vacant(entry) => {
                let shadow = if key.2 {
                    Some(memfd(&self.guest_fds)?)
                } else {
                    None
                };
                entry.insert(InodeLocks {
                    shadow,
                    owners: HashMap::new(),
                })
            }
        };
        // A file on a read-only mount takes its locks on the private copy, which anyone may
        // write. Otherwise the guest's own access mode decides, as a host process's would, so a
        // write lock through a file the guest opened read-only fails with `EBADF`.
        let base = inode.shadow.as_ref().map_or(file, GuestFile::get_file);
        let write = inode.shadow.is_some() || guest_writable;
        let created = !inode.owners.contains_key(&owner);
        if created {
            match open_description(base, write, &self.proc_self_fd, &self.guest_fds) {
                Ok((fd, writable)) => {
                    inode.owners.insert(
                        owner,
                        Owner {
                            file: fd,
                            writable,
                            ranges: Ranges::default(),
                            flock: false,
                            handles: HashSet::new(),
                        },
                    );
                    self.owners += 1;
                }
                Err(e) => {
                    self.remove_inode_if_unowned(key);
                    return Err(e);
                }
            }
        } else if write && !lock.flock && lock.typ == libc::F_WRLCK {
            let held = inode.owners.get_mut(&owner).unwrap();
            // A flock cannot move to a new description without a moment in which another
            // holder can take it, so an owner that holds one keeps its read-only description.
            if !held.writable && !held.flock {
                if let Some(fd) = reopen_writable(base, &self.proc_self_fd, &self.guest_fds)? {
                    // A read-only owner now takes a write lock. The new description takes the
                    // owner's read ranges before the old one drops them, so nobody can take them
                    // in between, and nobody else holds a write lock over them. The old one
                    // drops them at once, or they would conflict with the owner's write lock.
                    for &(start, end, typ) in &held.ranges.0 {
                        if let Err(e) = ofd_setlk(fd.get_file(), typ, start, end) {
                            self.closing.push(fd);
                            return Err(e);
                        }
                    }
                    let old = std::mem::replace(&mut held.file, fd);
                    ofd_setlk(old.get_file(), libc::F_UNLCK, 0, OFFSET_MAX)?;
                    self.closing.push(old);
                    held.writable = true;
                }
            }
        }

        let held = inode.owners.get_mut(&owner).unwrap();
        let status = if lock.flock {
            let operation = if lock.typ == libc::F_WRLCK {
                libc::LOCK_EX
            } else {
                libc::LOCK_SH
            };
            flock(held.file.get_file(), operation | libc::LOCK_NB)
        } else {
            ofd_setlk(held.file.get_file(), lock.typ, lock.start, lock.end)
        };
        match status {
            Ok(()) => {
                if let Some(ranges) = ranges {
                    self.ranges = self.ranges - held.ranges.0.len() + ranges.0.len();
                    held.ranges = ranges;
                } else {
                    held.flock = true;
                }
                Ok(())
            }
            // A new owner stays after a conflict, so that a guest that polls for the lock does
            // not open and close the host file each time. The owner limit, the reap, a close and
            // the release of its open files bound it.
            Err(e) if is_conflict(&e) => {
                // A refused flock conversion lost the old lock in the host kernel.
                if lock.flock {
                    held.flock = false;
                }
                Err(io::Error::from_raw_os_error(libc::EAGAIN))
            }
            Err(e) => {
                let refused_write = e.raw_os_error() == Some(libc::EBADF) && write;
                if created {
                    self.remove_owner(key, owner);
                }
                // The guest may write the file, but the host refused a writable description, for
                // example because a host process runs the file.
                if refused_write {
                    Err(no_locks())
                } else {
                    Err(e)
                }
            }
        }
    }

    /// The first host lock that conflicts with `lock` for `owner`, tested through `file`, the
    /// descriptor of guest open file `handle`, whose key is `inode`, or `lock` with type
    /// `F_UNLCK` if none does.
    pub fn get(
        &self,
        file: &File,
        inode: InodeKey,
        handle: u64,
        owner: u64,
        lock: Lock,
    ) -> io::Result<Lock> {
        check(lock)?;
        let inode = self.key_of(handle, inode);
        let free = Lock {
            typ: libc::F_UNLCK,
            ..lock
        };
        // The owner's own description skips its own locks. A file on a read-only mount has
        // no host locks of the guest to report unless it has a private copy.
        let probe = match self.inodes.get(&inode) {
            Some(locks) => match locks.owners.get(&owner) {
                Some(held) => held.file.get_file(),
                None => locks.shadow.as_ref().map_or(file, GuestFile::get_file),
            },
            None if inode.2 => return Ok(free),
            None => file,
        };
        ofd_getlk(probe, lock)
    }

    /// Drop the POSIX locks of `owner` on the inode `(dev, ino)`, through any mount, as a close
    /// of any of the owner's descriptors of a file does, and take out its descriptions that hold
    /// nothing now.
    pub fn flush(&mut self, (dev, ino): (u64, u64), owner: u64) -> (io::Result<()>, Closed) {
        let all = Lock {
            typ: libc::F_UNLCK,
            start: 0,
            end: OFFSET_MAX,
            flock: false,
        };
        let result = self.unlock((dev, ino, false), owner, all);
        for read_only in [false, true] {
            let key = (dev, ino, read_only);
            let empty = self
                .inodes
                .get(&key)
                .and_then(|inode| inode.owners.get(&owner))
                .is_some_and(Owner::holds_nothing);
            if empty {
                self.remove_owner(key, owner);
            }
        }
        (result, self.take_closed())
    }

    /// Close the descriptions of the owners that locked only through guest open file `handle`,
    /// now that the guest has released it.
    pub fn release(&mut self, handle: u64) -> Closed {
        if let Some(key) = self.handles.remove(&handle) {
            let mut gone = Vec::new();
            if let Some(inode) = self.inodes.get_mut(&key) {
                for (&owner, held) in inode.owners.iter_mut() {
                    if held.handles.remove(&handle) {
                        self.pairs -= 1;
                        if held.handles.is_empty() {
                            gone.push(owner);
                        }
                    }
                }
            }
            for owner in gone {
                self.remove_owner(key, owner);
            }
        }
        self.take_closed()
    }

    /// Whether the guest holds any lock here.
    pub fn holds_locks(&self) -> bool {
        self.inodes
            .values()
            .flat_map(|inode| inode.owners.values())
            .any(|held| !held.holds_nothing())
    }

    #[cfg(test)]
    pub fn is_empty(&self) -> bool {
        self.inodes.is_empty()
            && self.handles.is_empty()
            && (self.owners, self.ranges, self.pairs) == (0, 0, 0)
    }

    pub fn clear(&mut self) -> Closed {
        for inode in std::mem::take(&mut self.inodes).into_values() {
            self.closing
                .extend(inode.owners.into_values().map(|held| held.file));
        }
        self.handles.clear();
        self.owners = 0;
        self.ranges = 0;
        self.pairs = 0;
        self.take_closed()
    }

    /// Take the owners that hold nothing out of the table.
    fn reap_empty_owners(&mut self) {
        let empty: Vec<(InodeKey, u64)> = self
            .inodes
            .iter()
            .flat_map(|(&key, inode)| {
                inode
                    .owners
                    .iter()
                    .filter(|(_, held)| held.holds_nothing())
                    .map(move |(&owner, _)| (key, owner))
            })
            .collect();
        for (key, owner) in empty {
            self.remove_owner(key, owner);
        }
    }

    fn remove_inode_if_unowned(&mut self, key: InodeKey) {
        if self
            .inodes
            .get(&key)
            .is_some_and(|inode| inode.owners.is_empty())
        {
            self.inodes.remove(&key);
        }
    }
}

/// Refuse a request the guest kernel never sends.
fn check(lock: Lock) -> io::Result<()> {
    let valid_type = matches!(lock.typ, libc::F_RDLCK | libc::F_WRLCK | libc::F_UNLCK);
    if !valid_type || lock.start > lock.end || lock.end > OFFSET_MAX {
        return Err(io::Error::from_raw_os_error(libc::EINVAL));
    }
    Ok(())
}

/// A conflict, which `F_OFD_SETLK` and `flock(LOCK_NB)` report only as `EAGAIN`. `EACCES` comes
/// from a security module that refuses the lock, which polling cannot change.
fn is_conflict(e: &io::Error) -> bool {
    e.raw_os_error() == Some(libc::EAGAIN)
}

/// A lock description on `base`'s inode, read-write if `write` and the host allows it, and
/// whether it is read-write.
fn open_description(
    base: &File,
    write: bool,
    proc_self_fd: &File,
    guest_fds: &Arc<GuestFdSemaphore>,
) -> io::Result<(GuestFile, bool)> {
    if write {
        if let Some(fd) = reopen_writable(base, proc_self_fd, guest_fds)? {
            return Ok((fd, true));
        }
    }
    Ok((
        reopen(base, libc::O_RDONLY, proc_self_fd, guest_fds)?,
        false,
    ))
}

/// A read-write description of `base`'s inode, or `None` if the host refuses one for a reason
/// that a read-only description avoids, such as a host process that runs the file. Any other
/// failure, such as a host lease that is breaking, fails the request.
fn reopen_writable(
    base: &File,
    proc_self_fd: &File,
    guest_fds: &Arc<GuestFdSemaphore>,
) -> io::Result<Option<GuestFile>> {
    match reopen(base, libc::O_RDWR, proc_self_fd, guest_fds) {
        Ok(fd) => Ok(Some(fd)),
        Err(e)
            if matches!(
                e.raw_os_error(),
                Some(libc::ETXTBSY) | Some(libc::EACCES) | Some(libc::EPERM) | Some(libc::EROFS)
            ) =>
        {
            Ok(None)
        }
        Err(e) => Err(e),
    }
}

/// A new description of `base`'s inode with access mode `access`, counted against the guest
/// descriptor limit. `O_NONBLOCK` makes the open fail with `EAGAIN`, which the guest retries,
/// instead of waiting with the table locked for a host lease to break.
fn reopen(
    base: &File,
    access: i32,
    proc_self_fd: &File,
    guest_fds: &Arc<GuestFdSemaphore>,
) -> io::Result<GuestFile> {
    let fd = reopen_fd_through_proc(
        base,
        access | libc::O_NONBLOCK | libc::O_CLOEXEC,
        proc_self_fd,
    )?;
    guest_fds.allocate(fd).map_err(|_| no_locks())
}

/// The error for a request that a limit refuses, as fcntl(2) and flock(2) report it.
fn no_locks() -> io::Error {
    io::Error::from_raw_os_error(libc::ENOLCK)
}

fn flock_struct(typ: i32, start: u64, end: u64) -> libc::flock {
    // Safe because an all-zero flock is valid, and OFD requests need `l_pid` 0.
    let mut fl: libc::flock = unsafe { std::mem::zeroed() };
    fl.l_type = typ as libc::c_short;
    fl.l_whence = libc::SEEK_SET as libc::c_short;
    fl.l_start = start as libc::off_t;
    fl.l_len = if end == OFFSET_MAX {
        0
    } else {
        (end - start + 1) as libc::off_t
    };
    fl
}

fn ofd_setlk(file: &File, typ: i32, start: u64, end: u64) -> io::Result<()> {
    let fl = flock_struct(typ, start, end);
    // Safe because `file` is open and `fl` outlives the call.
    if unsafe { libc::fcntl(file.as_raw_fd(), libc::F_OFD_SETLK, &fl) } < 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(())
}

fn ofd_getlk(file: &File, lock: Lock) -> io::Result<Lock> {
    let mut fl = flock_struct(lock.typ, lock.start, lock.end);
    // Safe because `file` is open and `fl` is a writable flock for the call.
    if unsafe { libc::fcntl(file.as_raw_fd(), libc::F_OFD_GETLK, &mut fl) } < 0 {
        return Err(io::Error::last_os_error());
    }
    let typ = fl.l_type as i32;
    if typ == libc::F_UNLCK {
        return Ok(Lock {
            typ: libc::F_UNLCK,
            ..lock
        });
    }
    let start = fl.l_start as u64;
    let end = if fl.l_len == 0 {
        OFFSET_MAX
    } else {
        start + fl.l_len as u64 - 1
    };
    Ok(Lock {
        typ,
        start,
        end,
        flock: false,
    })
}

fn flock(file: &File, operation: i32) -> io::Result<()> {
    // Safe because `file` is open for the call.
    if unsafe { libc::flock(file.as_raw_fd(), operation) } < 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(())
}

/// Whether `file` sits on a read-only mount, such as a read-only volume bound into the shared
/// directory, whose export would otherwise be writable.
pub(super) fn on_read_only_mount(file: &File) -> io::Result<bool> {
    Ok(fstatvfs(file)?.f_flag & libc::ST_RDONLY != 0)
}

fn opened_for_writing(file: &File) -> io::Result<bool> {
    // Safe because `file` is open for the call.
    let flags = unsafe { libc::fcntl(file.as_raw_fd(), libc::F_GETFL) };
    if flags < 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(flags & libc::O_ACCMODE != libc::O_RDONLY)
}

/// A private, empty file for the locks of a file on a read-only mount.
fn memfd(guest_fds: &Arc<GuestFdSemaphore>) -> io::Result<GuestFile> {
    let name = CStr::from_bytes_with_nul(b"virtiofsd-lock\0").unwrap();
    // Safe because `name` is a valid C string.
    let fd: RawFd = unsafe { libc::memfd_create(name.as_ptr(), libc::MFD_CLOEXEC) };
    if fd < 0 {
        return Err(io::Error::last_os_error());
    }
    // Safe because `fd` was just created and nothing else owns it.
    guest_fds
        .allocate(unsafe { File::from_raw_fd(fd) })
        .map_err(|_| no_locks())
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;
    use std::fs::OpenOptions;
    use std::path::{Path, PathBuf};
    use std::sync::atomic::{AtomicUsize, Ordering};

    /// A temporary file's or directory's path, which removes it when dropped, also when a test
    /// fails.
    pub(in crate::passthrough) struct TempPath(pub PathBuf);

    impl Drop for TempPath {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.0).or_else(|_| std::fs::remove_dir_all(&self.0));
        }
    }

    fn temp_file() -> (TempPath, File) {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let path = std::env::temp_dir().join(format!(
            "virtiofsd-locks-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(true)
            .open(&path)
            .unwrap();
        (TempPath(path), file)
    }

    fn table_with_fd_limit(limit: u64) -> LockTable {
        LockTable::new(
            Arc::new(GuestFdSemaphore::new(limit)),
            File::open("/proc/self/fd").unwrap(),
        )
    }

    impl LockTable {
        fn try_set(
            &mut self,
            file: &File,
            inode: InodeKey,
            handle: u64,
            owner: u64,
            lock: Lock,
            wait: bool,
        ) -> io::Result<()> {
            self.set(file, inode, handle, owner, lock, wait).0
        }

        fn try_flush(&mut self, inode: (u64, u64), owner: u64) -> io::Result<()> {
            self.flush(inode, owner).0
        }
    }

    fn table() -> LockTable {
        table_with_fd_limit(1 << 20)
    }

    fn inode(file: &File) -> (u64, u64) {
        use std::os::unix::fs::MetadataExt;
        let meta = file.metadata().unwrap();
        (meta.dev(), meta.ino())
    }

    /// The key of `file`'s inode, reached through a writable mount.
    fn key(file: &File) -> InodeKey {
        let (dev, ino) = inode(file);
        (dev, ino, false)
    }

    fn posix(typ: i32, start: u64, end: u64) -> Lock {
        Lock {
            typ,
            start,
            end,
            flock: false,
        }
    }

    fn flock_lock(typ: i32) -> Lock {
        Lock {
            typ,
            start: 0,
            end: OFFSET_MAX,
            flock: true,
        }
    }

    fn errno<T>(result: io::Result<T>) -> Option<i32> {
        result.err().and_then(|e| e.raw_os_error())
    }

    /// Whether a host process could take an exclusive OFD lock on `path` now.
    pub(in crate::passthrough) fn host_can_lock(path: &Path) -> bool {
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .open(path)
            .unwrap();
        ofd_setlk(&file, libc::F_WRLCK, 0, OFFSET_MAX).is_ok()
    }

    /// Whether a host process could take an exclusive flock on `path` now.
    fn host_can_flock(path: &Path) -> bool {
        flock(&File::open(path).unwrap(), libc::LOCK_EX | libc::LOCK_NB).is_ok()
    }

    #[test]
    fn guest_owners_exclude_each_other_and_the_host() {
        let (path, file) = temp_file();
        let mut locks = table();

        locks
            .try_set(&file, key(&file), 1, 10, posix(libc::F_WRLCK, 0, 9), false)
            .unwrap();
        assert_eq!(
            errno(locks.try_set(&file, key(&file), 1, 11, posix(libc::F_RDLCK, 5, 5), false)),
            Some(libc::EAGAIN)
        );
        assert_eq!(
            errno(locks.try_set(&file, key(&file), 1, 11, posix(libc::F_RDLCK, 5, 5), true)),
            Some(libc::EOPNOTSUPP)
        );
        assert!(!host_can_lock(&path.0));
        assert_eq!(
            locks
                .get(&file, key(&file), 1, 11, posix(libc::F_RDLCK, 0, 0))
                .unwrap()
                .typ,
            libc::F_WRLCK
        );
        assert_eq!(
            locks
                .get(&file, key(&file), 1, 10, posix(libc::F_RDLCK, 0, 0))
                .unwrap()
                .typ,
            libc::F_UNLCK
        );

        locks
            .try_set(
                &file,
                key(&file),
                1,
                10,
                posix(libc::F_UNLCK, 0, OFFSET_MAX),
                false,
            )
            .unwrap();
        assert!(host_can_lock(&path.0));
    }

    #[test]
    fn flush_drops_the_owners_posix_locks() {
        let (path, file) = temp_file();
        let mut locks = table();

        locks
            .try_set(&file, key(&file), 1, 10, posix(libc::F_WRLCK, 0, 0), false)
            .unwrap();
        locks.try_flush(inode(&file), 11).unwrap();
        assert!(!host_can_lock(&path.0));
        locks.try_flush(inode(&file), 10).unwrap();
        assert!(host_can_lock(&path.0));
        assert_eq!((locks.ranges, locks.owners), (0, 0));
        assert!(locks.inodes.is_empty());
    }

    /// A guest that polls for a lock keeps its owner and its description, and does not open and
    /// close the host file on each poll.
    #[test]
    fn a_waiter_keeps_its_owner() {
        let (_path, file) = temp_file();
        let mut locks = table();

        locks
            .try_set(&file, key(&file), 1, 10, posix(libc::F_WRLCK, 0, 0), false)
            .unwrap();
        for _ in 0..3 {
            assert_eq!(
                errno(locks.try_set(&file, key(&file), 2, 11, posix(libc::F_WRLCK, 0, 0), true)),
                Some(libc::EOPNOTSUPP)
            );
            assert_eq!(locks.owners, 2);
        }
        drop(locks.release(2));
        assert_eq!(locks.owners, 1);
    }

    /// The guest closes an OFD lock's or a flock's open file without an unlock, so the release of
    /// that file must drop it, while an owner that also locked through another open file keeps
    /// its locks.
    #[test]
    fn release_drops_the_owners_of_that_open_file_only() {
        let (path, file) = temp_file();
        let mut locks = table();

        locks
            .try_set(&file, key(&file), 1, 10, flock_lock(libc::F_WRLCK), false)
            .unwrap();
        locks
            .try_set(&file, key(&file), 1, 20, posix(libc::F_RDLCK, 0, 0), false)
            .unwrap();
        locks
            .try_set(&file, key(&file), 2, 20, posix(libc::F_RDLCK, 5, 5), false)
            .unwrap();
        drop(locks.release(1));
        assert_eq!(locks.owners, 1);
        assert!(!host_can_lock(&path.0));
        drop(locks.release(2));
        assert_eq!((locks.owners, locks.ranges), (0, 0));
        assert!(locks.inodes.is_empty() && locks.handles.is_empty());
        assert!(host_can_lock(&path.0));
    }

    #[test]
    fn flocks_exclude_each_other_but_not_posix_locks() {
        let (_path, file) = temp_file();
        let mut locks = table();

        locks
            .try_set(&file, key(&file), 1, 10, flock_lock(libc::F_RDLCK), false)
            .unwrap();
        locks
            .try_set(&file, key(&file), 2, 11, flock_lock(libc::F_RDLCK), false)
            .unwrap();
        assert_eq!(
            errno(locks.try_set(&file, key(&file), 3, 12, flock_lock(libc::F_WRLCK), false)),
            Some(libc::EAGAIN)
        );
        locks
            .try_set(
                &file,
                key(&file),
                3,
                12,
                posix(libc::F_WRLCK, 0, OFFSET_MAX),
                false,
            )
            .unwrap();
    }

    #[test]
    fn read_only_owner_upgrades_without_losing_its_read_locks() {
        let (path, _) = temp_file();
        let reader = File::open(&path.0).unwrap();
        let writer = OpenOptions::new()
            .read(true)
            .write(true)
            .open(&path.0)
            .unwrap();
        let mut locks = table();

        locks
            .try_set(
                &reader,
                key(&reader),
                1,
                10,
                posix(libc::F_RDLCK, 0, 0),
                false,
            )
            .unwrap();
        locks
            .try_set(
                &writer,
                key(&writer),
                2,
                10,
                posix(libc::F_WRLCK, 5, 5),
                false,
            )
            .unwrap();
        // The owner's own read lock does not stand in the way of its write lock.
        locks
            .try_set(
                &writer,
                key(&writer),
                2,
                10,
                posix(libc::F_WRLCK, 0, 0),
                false,
            )
            .unwrap();
        assert_eq!(
            errno(locks.try_set(
                &writer,
                key(&writer),
                2,
                11,
                posix(libc::F_WRLCK, 0, 0),
                false
            )),
            Some(libc::EAGAIN)
        );
    }

    /// A write lock through a file the guest opened read-only fails as it does on the host, and
    /// leaves no owner behind.
    #[test]
    fn write_lock_through_a_read_only_file_is_refused() {
        let (path, _) = temp_file();
        let reader = File::open(&path.0).unwrap();
        let mut locks = table();

        assert_eq!(
            errno(locks.try_set(
                &reader,
                key(&reader),
                1,
                10,
                posix(libc::F_WRLCK, 0, 0),
                false
            )),
            Some(libc::EBADF)
        );
        assert_eq!(locks.owners, 0);
        assert!(locks.inodes.is_empty());
        assert!(host_can_lock(&path.0));
    }

    /// An owner whose flock sits on a read-only description keeps the flock when a write lock
    /// would need a new description. A guest reaches this through one open file whose writable
    /// description the host refused at first, for example while a host process ran the file,
    /// which the test stands in for with a read-only and a writable open file.
    #[test]
    fn an_owner_keeps_its_flock_when_it_cannot_upgrade() {
        let (path, _) = temp_file();
        let reader = File::open(&path.0).unwrap();
        let writer = OpenOptions::new()
            .read(true)
            .write(true)
            .open(&path.0)
            .unwrap();
        let mut locks = table();

        locks
            .try_set(
                &reader,
                key(&reader),
                1,
                10,
                flock_lock(libc::F_WRLCK),
                false,
            )
            .unwrap();
        assert_eq!(
            errno(locks.try_set(
                &writer,
                key(&writer),
                2,
                10,
                posix(libc::F_WRLCK, 0, 0),
                false
            )),
            Some(libc::ENOLCK)
        );
        assert!(!host_can_flock(&path.0));
    }

    /// An upgrade needs a second descriptor for a moment, and at the limit it fails as a lack of
    /// locks, not as a write lock through a read-only file.
    #[test]
    fn an_upgrade_at_the_guest_fd_limit_fails_with_enolck() {
        let (path, _) = temp_file();
        let reader = File::open(&path.0).unwrap();
        let writer = OpenOptions::new()
            .read(true)
            .write(true)
            .open(&path.0)
            .unwrap();
        let mut locks = table_with_fd_limit(1);

        locks
            .try_set(
                &reader,
                key(&reader),
                1,
                10,
                posix(libc::F_RDLCK, 0, 0),
                false,
            )
            .unwrap();
        assert_eq!(
            errno(locks.try_set(
                &writer,
                key(&writer),
                2,
                10,
                posix(libc::F_WRLCK, 5, 5),
                false
            )),
            Some(libc::ENOLCK)
        );
    }

    /// An owner records each open file it locked through, up to a limit, and an unlock records
    /// none.
    #[test]
    fn owners_record_open_files_up_to_a_limit() {
        let (_path, file) = temp_file();
        let mut locks = table();
        let lock = posix(libc::F_RDLCK, 0, 0);

        for handle in 0..MAX_LOCK_HANDLES as u64 {
            locks
                .try_set(&file, key(&file), handle, 10, lock, false)
                .unwrap();
        }
        assert_eq!(locks.pairs, MAX_LOCK_HANDLES);
        let next = MAX_LOCK_HANDLES as u64;
        assert_eq!(
            errno(locks.try_set(&file, key(&file), next, 10, lock, false)),
            Some(libc::ENOLCK)
        );
        locks
            .try_set(
                &file,
                key(&file),
                next,
                10,
                posix(libc::F_UNLCK, 5, 5),
                false,
            )
            .unwrap();
        assert_eq!(locks.pairs, MAX_LOCK_HANDLES);

        drop(locks.release(0));
        locks
            .try_set(&file, key(&file), next, 10, lock, false)
            .unwrap();
        for handle in 1..=next {
            drop(locks.release(handle));
        }
        assert!(locks.is_empty());
    }

    #[test]
    fn owners_count_against_the_guest_fd_limit() {
        let (_path, file) = temp_file();
        let (_other_path, other) = temp_file();
        let mut locks = table_with_fd_limit(1);

        locks
            .try_set(&file, key(&file), 1, 10, posix(libc::F_RDLCK, 0, 0), false)
            .unwrap();
        assert_eq!(
            errno(locks.try_set(&file, key(&file), 1, 11, posix(libc::F_RDLCK, 0, 0), false)),
            Some(libc::ENOLCK)
        );
        assert_eq!(
            errno(locks.try_set(
                &other,
                key(&other),
                2,
                12,
                posix(libc::F_RDLCK, 0, 0),
                false
            )),
            Some(libc::ENOLCK)
        );
        assert_eq!((locks.owners, locks.inodes.len()), (1, 1));

        drop(locks.release(1));
        locks
            .try_set(&file, key(&file), 1, 11, posix(libc::F_RDLCK, 0, 0), false)
            .unwrap();
    }

    /// Locks belong to the inode, so an owner that locks one file through two paths does not
    /// conflict with itself, and a close through either path drops all of its POSIX locks.
    #[test]
    fn an_owner_locks_one_inode_through_any_path() {
        let (path, file) = temp_file();
        let link = TempPath(path.0.with_extension("link"));
        std::fs::hard_link(&path.0, &link.0).unwrap();
        let linked = OpenOptions::new()
            .read(true)
            .write(true)
            .open(&link.0)
            .unwrap();
        let mut locks = table();

        locks
            .try_set(&file, key(&file), 1, 10, posix(libc::F_WRLCK, 0, 9), false)
            .unwrap();
        locks
            .try_set(
                &linked,
                key(&linked),
                2,
                10,
                posix(libc::F_WRLCK, 5, 19),
                false,
            )
            .unwrap();
        assert_eq!(locks.ranges, 1);
        locks.try_flush(inode(&linked), 10).unwrap();
        assert!(host_can_lock(&path.0));
    }

    /// A host lease that is breaking fails the reopen at once, instead of holding the table
    /// until the lease breaks.
    #[test]
    fn a_breaking_host_lease_fails_the_reopen() {
        // Linux's `F_SETSIG`, which the libc crate does not define.
        const F_SETSIG: i32 = 10;
        let (path, file) = temp_file();
        drop(file);
        let leased = File::open(&path.0).unwrap();
        // Safe because `leased` is open. SIGURG, which the process ignores, replaces the default
        // SIGIO for the lease break, which would end the test process.
        unsafe {
            assert_eq!(libc::fcntl(leased.as_raw_fd(), F_SETSIG, libc::SIGURG), 0);
            assert_eq!(
                libc::fcntl(leased.as_raw_fd(), libc::F_SETLEASE, libc::F_RDLCK),
                0,
                "TMPDIR must support leases, with fs.leases-enable=1: {}",
                io::Error::last_os_error()
            );
        }
        let guest_fds = Arc::new(GuestFdSemaphore::new(16));
        let proc_self_fd = File::open("/proc/self/fd").unwrap();

        assert_eq!(
            errno(reopen_writable(&leased, &proc_self_fd, &guest_fds)),
            Some(libc::EAGAIN)
        );
    }

    /// The locks of a file on a read-only mount exclude each other on a private copy, and the
    /// host never sees them.
    #[test]
    fn read_only_mount_locks_stay_in_the_guest() {
        let (path, _) = temp_file();
        let reader = File::open(&path.0).unwrap();
        let (dev, ino) = inode(&reader);
        let read_only = (dev, ino, true);
        let mut locks = table();

        locks
            .try_set(&reader, read_only, 1, 10, flock_lock(libc::F_WRLCK), false)
            .unwrap();
        assert_eq!(
            errno(locks.try_set(&reader, read_only, 2, 11, flock_lock(libc::F_RDLCK), false)),
            Some(libc::EAGAIN)
        );
        locks
            .try_set(&reader, read_only, 2, 11, posix(libc::F_RDLCK, 0, 0), false)
            .unwrap();
        assert_eq!(
            locks
                .get(&reader, read_only, 1, 10, posix(libc::F_WRLCK, 0, 0))
                .unwrap()
                .typ,
            libc::F_RDLCK
        );
        assert!(host_can_lock(&path.0));
        assert!(host_can_flock(&path.0));
    }

    /// A handle keeps the key of its first lock, so its later locks join the same entry after
    /// its mount turns read-only.
    #[test]
    fn a_handle_keeps_its_key_when_its_mount_turns_read_only() {
        let (_path, file) = temp_file();
        let (dev, ino) = inode(&file);
        let mut locks = table();

        for (read_only, byte) in [(false, 0), (true, 1)] {
            locks
                .try_set(
                    &file,
                    (dev, ino, read_only),
                    1,
                    10,
                    posix(libc::F_WRLCK, byte, byte),
                    false,
                )
                .unwrap();
        }
        assert_eq!((locks.inodes.len(), locks.ranges), (1, 1));
    }

    /// An unlock through another open file of the owner reaches its host lock after the mount
    /// turns read-only.
    #[test]
    fn an_unlock_reaches_the_owners_locks_through_every_mount() {
        let (path, file) = temp_file();
        let (dev, ino) = inode(&file);
        let mut locks = table();

        locks
            .try_set(
                &file,
                (dev, ino, false),
                1,
                10,
                posix(libc::F_WRLCK, 0, 0),
                false,
            )
            .unwrap();
        locks
            .try_set(
                &file,
                (dev, ino, true),
                2,
                10,
                posix(libc::F_UNLCK, 0, 0),
                false,
            )
            .unwrap();
        assert!(host_can_lock(&path.0));
        assert_eq!(locks.ranges, 0);
    }

    /// A close drops the owner's POSIX locks on the inode through every mount.
    #[test]
    fn flush_drops_the_owners_locks_through_every_mount() {
        let (path, file) = temp_file();
        let (dev, ino) = inode(&file);
        let mut locks = table();

        locks
            .try_set(
                &file,
                (dev, ino, false),
                1,
                10,
                posix(libc::F_WRLCK, 0, 0),
                false,
            )
            .unwrap();
        locks
            .try_set(
                &file,
                (dev, ino, true),
                2,
                10,
                posix(libc::F_WRLCK, 0, 0),
                false,
            )
            .unwrap();
        locks.try_flush((dev, ino), 10).unwrap();
        assert_eq!(locks.ranges, 0);
        assert!(host_can_lock(&path.0));
    }

    /// A flock conversion that meets a conflict loses the old flock, as flock(2) does.
    #[test]
    fn a_refused_flock_conversion_loses_the_old_lock() {
        let (path, file) = temp_file();
        let mut locks = table();

        locks
            .try_set(&file, key(&file), 1, 10, flock_lock(libc::F_RDLCK), false)
            .unwrap();
        locks
            .try_set(&file, key(&file), 2, 11, flock_lock(libc::F_RDLCK), false)
            .unwrap();
        assert_eq!(
            errno(locks.try_set(&file, key(&file), 1, 10, flock_lock(libc::F_WRLCK), false)),
            Some(libc::EAGAIN)
        );
        locks
            .try_set(&file, key(&file), 2, 11, flock_lock(libc::F_UNLCK), false)
            .unwrap();
        assert!(host_can_flock(&path.0));
        assert!(!locks.holds_locks());
    }

    /// At the pair limit, owners that hold nothing make room for a new pair.
    #[test]
    fn the_pair_limit_reaps_owners_that_hold_nothing() {
        let (_path, file) = temp_file();
        let mut locks = table();

        for handle in 0..MAX_LOCK_HANDLES as u64 {
            locks
                .try_set(
                    &file,
                    key(&file),
                    handle,
                    10,
                    posix(libc::F_RDLCK, 0, 0),
                    false,
                )
                .unwrap();
        }
        locks
            .try_set(&file, key(&file), 0, 10, posix(libc::F_UNLCK, 0, 0), false)
            .unwrap();
        locks
            .try_set(&file, key(&file), 1, 11, posix(libc::F_RDLCK, 0, 0), false)
            .unwrap();
        assert_eq!((locks.owners, locks.pairs), (1, 1));
    }

    /// A file on a read-only mount reports none of the host's locks, which the guest cannot
    /// take part in.
    #[test]
    fn getlk_on_a_read_only_mount_ignores_host_locks() {
        let (path, file) = temp_file();
        let host = OpenOptions::new()
            .read(true)
            .write(true)
            .open(&path.0)
            .unwrap();
        ofd_setlk(&host, libc::F_WRLCK, 0, OFFSET_MAX).unwrap();
        let (dev, ino) = inode(&file);
        let locks = table();

        let found = locks
            .get(&file, (dev, ino, true), 1, 10, posix(libc::F_RDLCK, 0, 0))
            .unwrap();
        assert_eq!(found.typ, libc::F_UNLCK);
        let found = locks
            .get(&file, (dev, ino, false), 1, 10, posix(libc::F_RDLCK, 0, 0))
            .unwrap();
        assert_eq!(found.typ, libc::F_WRLCK);
    }

    /// A write lock through a read-only open file fails as on the host, also for an owner that
    /// already holds a writable description.
    #[test]
    fn a_write_lock_needs_a_writable_open_file() {
        let (path, file) = temp_file();
        let reader = File::open(&path.0).unwrap();
        let mut locks = table();

        locks
            .try_set(&file, key(&file), 1, 10, posix(libc::F_WRLCK, 0, 0), false)
            .unwrap();
        assert_eq!(
            errno(locks.try_set(
                &reader,
                key(&reader),
                2,
                10,
                posix(libc::F_WRLCK, 5, 5),
                false
            )),
            Some(libc::EBADF)
        );
    }

    /// At the owner limit, owners that hold nothing make room for a new owner.
    #[test]
    fn the_owner_limit_reaps_owners_that_hold_nothing() {
        let (_path, file) = temp_file();
        let mut locks = table();

        for owner in 0..MAX_LOCK_OWNERS as u64 {
            locks
                .try_set(
                    &file,
                    key(&file),
                    owner,
                    owner,
                    posix(libc::F_RDLCK, 0, 0),
                    false,
                )
                .unwrap();
            locks
                .try_set(
                    &file,
                    key(&file),
                    owner,
                    owner,
                    posix(libc::F_UNLCK, 0, 0),
                    false,
                )
                .unwrap();
        }
        assert_eq!(locks.owners, MAX_LOCK_OWNERS);
        let next = MAX_LOCK_OWNERS as u64;
        locks
            .try_set(
                &file,
                key(&file),
                next,
                next,
                posix(libc::F_RDLCK, 0, 0),
                false,
            )
            .unwrap();
        assert_eq!((locks.owners, locks.pairs), (1, 1));
    }

    #[test]
    fn fragmented_locks_stop_at_the_range_limit() {
        let (_path, file) = temp_file();
        let mut locks = table();

        let refused = (0..10_000u64).find_map(|i| {
            errno(locks.try_set(
                &file,
                key(&file),
                1,
                10,
                posix(libc::F_RDLCK, i * 2, i * 2),
                false,
            ))
        });
        assert_eq!(refused, Some(libc::ENOLCK));
        assert_eq!(locks.ranges, MAX_LOCK_RANGES);
        locks
            .try_set(
                &file,
                key(&file),
                1,
                10,
                posix(libc::F_UNLCK, 0, OFFSET_MAX),
                false,
            )
            .unwrap();
        assert_eq!(locks.ranges, 0);
    }

    /// An unlock that splits a range still goes through at the limit for new locks.
    #[test]
    fn unlocks_split_ranges_above_the_lock_limit() {
        let (_path, file) = temp_file();
        let mut locks = table();

        locks
            .try_set(
                &file,
                key(&file),
                1,
                10,
                posix(libc::F_RDLCK, 0, 100),
                false,
            )
            .unwrap();
        for i in 0..MAX_LOCK_RANGES as u64 - 1 {
            let start = 200 + i * 2;
            locks
                .try_set(
                    &file,
                    key(&file),
                    1,
                    10,
                    posix(libc::F_RDLCK, start, start),
                    false,
                )
                .unwrap();
        }
        assert_eq!(locks.ranges, MAX_LOCK_RANGES);
        assert_eq!(
            errno(locks.try_set(
                &file,
                key(&file),
                1,
                10,
                posix(libc::F_RDLCK, 150, 150),
                false
            )),
            Some(libc::ENOLCK)
        );
        locks
            .try_set(
                &file,
                key(&file),
                1,
                10,
                posix(libc::F_UNLCK, 50, 50),
                false,
            )
            .unwrap();
        assert_eq!(locks.ranges, MAX_LOCK_RANGES + 1);
    }

    #[test]
    fn bad_requests_are_refused() {
        let (_path, file) = temp_file();
        let mut locks = table();

        for lock in [
            posix(7, 0, 0),
            posix(libc::F_RDLCK, 5, 4),
            posix(libc::F_RDLCK, 0, OFFSET_MAX + 1),
        ] {
            assert_eq!(
                errno(locks.try_set(&file, key(&file), 1, 10, lock, false)),
                Some(libc::EINVAL)
            );
        }
    }

    /// The limit holds only if `Ranges` counts what the kernel allocates.
    #[test]
    fn ranges_count_the_host_kernels_lock_records() {
        let (_path, file) = temp_file();
        let mut ranges = Ranges::default();
        let mut seed = 0x2545_f491_4f6c_dd1d_u64;
        for _ in 0..2000 {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            let typ = [libc::F_RDLCK, libc::F_WRLCK, libc::F_UNLCK][(seed % 3) as usize];
            let start = (seed >> 8) % 64;
            let end = if (seed >> 32) & 7 == 0 {
                OFFSET_MAX
            } else {
                start + (seed >> 16) % 16
            };
            ofd_setlk(&file, typ, start, end).unwrap();
            ranges = ranges.apply(start, end, typ);
            let records =
                std::fs::read_to_string(format!("/proc/self/fdinfo/{}", file.as_raw_fd()))
                    .unwrap()
                    .lines()
                    .filter(|line| line.starts_with("lock:"))
                    .count();
            assert_eq!(ranges.0.len(), records, "after {typ} {start}..={end}");
        }
    }
}
