//! Finished light caches on disk (--cache-dir). A file is named by a 128-bit hash of the very bytes the cache passes read
//! on the GPU, the shader source, the GPU and the macOS version included, so a hit is the same cache; anything else, or a file
//! whose content does not match its own hash, is a miss and the cache is built.
use std::io::{Read, Seek, Write};
use std::path::{Path, PathBuf};

const MAGIC: &[u8; 8] = b"REEVCAC1";

fn mum(a: u64, b: u64) -> u64 {
    let r = (a as u128).wrapping_mul(b as u128);
    (r as u64) ^ ((r >> 64) as u64)
}
fn block(d: &[u8], seed: u64) -> [u64; 2] {
    let (mut a, mut b) = (seed ^ 0xa076_1d64_78bd_642f, seed.rotate_left(32) ^ 0xe703_7ed1_a0b4_28db);
    let mut it = d.chunks_exact(16);
    for c in &mut it {
        let (x, y) = (u64::from_le_bytes(c[..8].try_into().unwrap()), u64::from_le_bytes(c[8..].try_into().unwrap()));
        a = mum(a ^ x, 0x8ebc_6af0_9c88_c6e3 ^ y).wrapping_add(a.rotate_left(29));
        b = mum(b ^ y, 0x5899_65cc_7537_4cc3 ^ x).wrapping_add(b.rotate_left(31));
    }
    let mut t = [0u8; 16];
    t[..it.remainder().len()].copy_from_slice(it.remainder());
    let (x, y) = (u64::from_le_bytes(t[..8].try_into().unwrap()), u64::from_le_bytes(t[8..].try_into().unwrap()));
    a = mum(a ^ x, 0x1d8e_4e27_c47d_124f ^ y) ^ d.len() as u64;
    b = mum(b ^ y, 0xeb44_acca_b455_d165 ^ x) ^ (d.len() as u64).rotate_left(17);
    [mum(a, 0xa076_1d64_78bd_642f) ^ b, mum(b, 0xe703_7ed1_a0b4_28db) ^ a]
}
/// Order, lengths and names of the parts count too.
pub struct Hash(Vec<u8>);
impl Hash {
    pub fn new() -> Hash {
        Hash(Vec::new())
    }
    pub fn add(&mut self, name: &str, d: &[u8]) {
        let c = d.len().div_ceil(16).max(1 << 20);
        let parts: Vec<[u64; 2]> = std::thread::scope(|s| d.chunks(c).enumerate().map(|(i, x)| s.spawn(move || block(x, i as u64))).collect::<Vec<_>>().into_iter().map(|h| h.join().unwrap()).collect());
        self.0.extend_from_slice(name.as_bytes());
        self.0.extend_from_slice(&(d.len() as u64).to_le_bytes());
        parts.iter().flatten().for_each(|x| self.0.extend_from_slice(&x.to_le_bytes()));
    }
    pub fn done(&self) -> [u64; 2] {
        block(&self.0, 5)
    }
}

pub struct Store {
    pub dir: PathBuf,
    pub limit: u64, // bytes
}
/// `all`: every pass and the direct light (a shot whose light changes needs them), else only what a still shot reads.
pub struct Meta {
    pub all: bool,
    pub cache_hash: u64,
}
fn head(key: [u64; 2], m: &Meta, sizes: &[usize], content: [u64; 2]) -> Vec<u8> {
    let mut v = MAGIC.to_vec();
    for x in [key[0], key[1], m.all as u64, m.cache_hash, content[0], content[1], sizes.len() as u64].into_iter().chain(sizes.iter().map(|&s| s as u64)) {
        v.extend_from_slice(&x.to_le_bytes());
    }
    v
}
impl Store {
    fn path(&self, key: [u64; 2], all: bool) -> PathBuf {
        self.dir.join(format!("{:016x}{:016x}{}.zcache", key[0], key[1], if all { "a" } else { "s" }))
    }
    /// Fills `out` and returns the stored cache hash, or None (a miss, with the reason when a file was there).
    pub fn load(&self, key: [u64; 2], all: bool, out: &mut [&mut [u8]]) -> Option<u64> {
        let p = self.path(key, all);
        let mut f = std::fs::File::open(&p).ok()?;
        let sizes: Vec<usize> = out.iter().map(|o| o.len()).collect();
        let r = (|| -> std::io::Result<Option<u64>> {
            let mut h = vec![0u8; 8 + 8 * (7 + sizes.len())];
            f.read_exact(&mut h)?;
            let w = |i: usize| u64::from_le_bytes(h[8 + i * 8..16 + i * 8].try_into().unwrap());
            let (ch, content) = (w(3), [w(4), w(5)]);
            if h != head(key, &Meta { all, cache_hash: ch }, &sizes, content) {
                return Ok(None);
            }
            // (read twice. `out` are the GPU's buffers: a damaged file must not leave anything there)
            let mut hs = Hash::new();
            for s in &sizes {
                let mut part = vec![0u8; *s];
                f.read_exact(&mut part)?;
                hs.add("", &part);
            }
            if hs.done() != content || f.read(&mut [0u8; 1])? != 0 {
                return Ok(None);
            }
            f.seek(std::io::SeekFrom::Start(h.len() as u64))?;
            for o in out.iter_mut() {
                f.read_exact(o)?;
            }
            Ok(Some(ch))
        })();
        match r {
            Ok(Some(h)) => {
                let _ = f.set_modified(std::time::SystemTime::now()); // the oldest used go first
                Some(h)
            }
            _ => {
                eprintln!("warn: the stored cache {} is damaged; built again", p.display());
                None
            }
        }
    }
    pub fn save(&self, key: [u64; 2], m: &Meta, data: &[&[u8]]) -> Result<u64, String> {
        let e = |x: std::io::Error| x.to_string();
        std::fs::create_dir_all(&self.dir).map_err(e)?;
        let size: u64 = data.iter().map(|d| d.len() as u64).sum::<u64>() + 4096;
        if size > self.limit {
            return Err(format!("{} MB is more than the folder may hold", size >> 20));
        }
        self.prune(self.limit - size);
        let mut hs = Hash::new();
        data.iter().for_each(|d| hs.add("", d));
        let sizes: Vec<usize> = data.iter().map(|o| o.len()).collect();
        let (p, tmp) = (self.path(key, m.all), self.dir.join(format!("part-{}.zcache", std::process::id())));
        let w = (|| {
            let mut f = std::fs::File::create(&tmp)?;
            f.write_all(&head(key, m, &sizes, hs.done()))?;
            data.iter().try_for_each(|d| f.write_all(d))?;
            std::fs::rename(&tmp, &p)
        })();
        if let Err(x) = w {
            let _ = std::fs::remove_file(&tmp);
            return Err(e(x));
        }
        Ok(size)
    }
    /// Deletes the least recently used caches until the folder's .zcache files are within `limit`. (not a file that another process is writing now,
    /// `part-PID.zcache`; one untouched for an hour was left by a run that was stopped.)
    fn prune(&self, limit: u64) {
        let ours = |p: &Path| p.extension().is_some_and(|x| x == "zcache") && { let mut b = [0u8; 8]; std::fs::File::open(p).and_then(|mut f| f.read_exact(&mut b)).is_ok() && &b == MAGIC };
        let mut v: Vec<(std::time::SystemTime, u64, PathBuf)> = std::fs::read_dir(&self.dir).into_iter().flatten().flatten().filter(|d| ours(&d.path())).filter(|d| !d.file_name().to_string_lossy().starts_with("part-") || d.metadata().and_then(|m| m.modified()).ok().and_then(|t| t.elapsed().ok()).is_some_and(|e| e.as_secs() > 3600)).filter_map(|d| d.metadata().ok().and_then(|m| Some((m.modified().ok()?, m.len(), d.path())))).collect();
        v.sort();
        let mut sum: u64 = v.iter().map(|x| x.1).sum();
        for (_, n, p) in v {
            if sum <= limit {
                break;
            }
            if std::fs::remove_file(&p).is_ok() {
                sum -= n;
            }
        }
    }
}
