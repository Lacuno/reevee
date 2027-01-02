//! Finished light on the disk (--cache-dir). A file is named by a 128-bit checksum of the very bytes that the light
//! passes read on the GPU, with the shaders, the GPU and the version of macOS among them. So a file with this name
//! holds the same light. A file whose content does not match its own checksum is left aside, and the light is computed.
use std::fs::File;
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime};

const FILE_MARK: &[u8; 8] = b"REEVCAC1";
/// Numbers of 8 bytes in a file's head, besides the sizes of its parts.
const HEAD_NUMBER_COUNT: usize = 7;

/// Both halves of the product mixed. The checksum is made for speed (gigabytes are read), not against someone who wants
/// to cheat.
fn multiply_and_fold(a: u64, b: u64) -> u64 {
    let product = (a as u128).wrapping_mul(b as u128);
    (product as u64) ^ ((product >> 64) as u64)
}

fn checksum_of(bytes: &[u8], seed: u64) -> [u64; 2] {
    let two_numbers = |sixteen_bytes: &[u8]| {
        let (first, second) = sixteen_bytes.split_at(8);
        (
            u64::from_le_bytes(first.try_into().unwrap()),
            u64::from_le_bytes(second.try_into().unwrap()),
        )
    };
    let mut first_half = seed ^ 0xa076_1d64_78bd_642f;
    let mut second_half = seed.rotate_left(32) ^ 0xe703_7ed1_a0b4_28db;
    let mut blocks = bytes.chunks_exact(16);
    for block in &mut blocks {
        let (first_number, second_number) = two_numbers(block);
        first_half = multiply_and_fold(first_half ^ first_number, 0x8ebc_6af0_9c88_c6e3 ^ second_number)
            .wrapping_add(first_half.rotate_left(29));
        second_half = multiply_and_fold(second_half ^ second_number, 0x5899_65cc_7537_4cc3 ^ first_number)
            .wrapping_add(second_half.rotate_left(31));
    }
    let mut last_block = [0u8; 16];
    last_block[..blocks.remainder().len()].copy_from_slice(blocks.remainder());
    let (first_number, second_number) = two_numbers(&last_block);
    let byte_count = bytes.len() as u64;
    first_half = multiply_and_fold(first_half ^ first_number, 0x1d8e_4e27_c47d_124f ^ second_number) ^ byte_count;
    second_half = multiply_and_fold(second_half ^ second_number, 0xeb44_acca_b455_d165 ^ first_number)
        ^ byte_count.rotate_left(17);
    [
        multiply_and_fold(first_half, 0xa076_1d64_78bd_642f) ^ second_half,
        multiply_and_fold(second_half, 0xe703_7ed1_a0b4_28db) ^ first_half,
    ]
}

/// A checksum of several parts; their order, lengths and names count too.
pub struct Checksum {
    /// each part's name, its length and the checksums of its pieces
    checksummed_parts: Vec<u8>,
}

impl Checksum {
    pub fn new() -> Checksum {
        Checksum {
            checksummed_parts: Vec::new(),
        }
    }

    pub fn add_part(&mut self, part_name: &str, bytes: &[u8]) {
        let piece_byte_count = bytes.len().div_ceil(16).max(1 << 20);
        let piece_checksums: Vec<[u64; 2]> = std::thread::scope(|scope| {
            let threads: Vec<_> = bytes
                .chunks(piece_byte_count)
                .enumerate()
                .map(|(piece_index, piece)| scope.spawn(move || checksum_of(piece, piece_index as u64)))
                .collect();
            threads.into_iter().map(|thread| thread.join().unwrap()).collect()
        });
        self.checksummed_parts.extend_from_slice(part_name.as_bytes());
        self.checksummed_parts
            .extend_from_slice(&(bytes.len() as u64).to_le_bytes());
        for piece_checksum in piece_checksums.as_flattened() {
            self.checksummed_parts.extend_from_slice(&piece_checksum.to_le_bytes());
        }
    }

    pub fn finish(&self) -> [u64; 2] {
        checksum_of(&self.checksummed_parts, 5)
    }
}

/// The folder of --cache-dir.
pub struct LightFolder {
    pub folder_path: PathBuf,
    pub folder_byte_limit: u64,
}

pub struct LightFileFacts {
    /// every pass and the direct light (a shot whose light changes needs them); else only what a still shot reads
    pub has_all_passes: bool,
    /// of the finished light, for the run's report
    pub finished_light_checksum: u64,
}

fn file_head(
    light_hash: [u64; 2],
    light_file_facts: &LightFileFacts,
    part_sizes: &[usize],
    content_checksum: [u64; 2],
) -> Vec<u8> {
    let numbers: [u64; HEAD_NUMBER_COUNT] = [
        light_hash[0],
        light_hash[1],
        light_file_facts.has_all_passes as u64,
        light_file_facts.finished_light_checksum,
        content_checksum[0],
        content_checksum[1],
        part_sizes.len() as u64,
    ];
    let mut head = FILE_MARK.to_vec();
    for number in numbers
        .into_iter()
        .chain(part_sizes.iter().map(|&part_size| part_size as u64))
    {
        head.extend_from_slice(&number.to_le_bytes());
    }
    head
}

impl LightFolder {
    fn path_of_light(&self, light_hash: [u64; 2], has_all_passes: bool) -> PathBuf {
        let kind = if has_all_passes { "a" } else { "s" };
        self.folder_path
            .join(format!("{:016x}{:016x}{kind}.zcache", light_hash[0], light_hash[1]))
    }

    /// Fills `parts` and returns the light's checksum. None: there is no such file, or it is damaged (then it says so).
    pub fn load_light(&self, light_hash: [u64; 2], has_all_passes: bool, parts: &mut [&mut [u8]]) -> Option<u64> {
        let light_path = self.path_of_light(light_hash, has_all_passes);
        let mut light_file = File::open(&light_path).ok()?;
        let Ok(Some(finished_light_checksum)) = read_light(&mut light_file, light_hash, has_all_passes, parts) else {
            eprintln!(
                "warn: the stored cache {} is damaged; built again",
                light_path.display()
            );
            return None;
        };
        let _ = light_file.set_modified(SystemTime::now()); // (the files used longest ago are deleted first)
        Some(finished_light_checksum)
    }

    /// Out: how large the file is at most (its parts, and room for the head; the log says it in MB).
    pub fn save_light(
        &self,
        light_hash: [u64; 2],
        light_file_facts: &LightFileFacts,
        parts: &[&[u8]],
    ) -> Result<u64, String> {
        const ROOM_FOR_HEAD: u64 = 4096;
        std::fs::create_dir_all(&self.folder_path).map_err(|error| error.to_string())?;
        let part_sizes: Vec<usize> = parts.iter().map(|part| part.len()).collect();
        let largest_file_byte_count = part_sizes.iter().sum::<usize>() as u64 + ROOM_FOR_HEAD;
        if largest_file_byte_count > self.folder_byte_limit {
            return Err(format!(
                "{} MB is more than the folder may hold",
                largest_file_byte_count >> 20
            ));
        }
        self.delete_least_recently_used(self.folder_byte_limit - largest_file_byte_count);
        let mut content_checksum = Checksum::new();
        parts.iter().for_each(|part| content_checksum.add_part("", part));
        let unfinished_path = self.folder_path.join(format!("part-{}.zcache", std::process::id()));
        let write_file = || {
            let mut file = File::create(&unfinished_path)?;
            file.write_all(&file_head(
                light_hash,
                light_file_facts,
                &part_sizes,
                content_checksum.finish(),
            ))?;
            parts.iter().try_for_each(|part| file.write_all(part))?;
            std::fs::rename(
                &unfinished_path,
                self.path_of_light(light_hash, light_file_facts.has_all_passes),
            )
        };
        write_file().map_err(|error| {
            let _ = std::fs::remove_file(&unfinished_path);
            error.to_string()
        })?;
        Ok(largest_file_byte_count)
    }

    /// Deletes our files that were used longest ago until the others take no more than this.
    fn delete_least_recently_used(&self, allowed_byte_count: u64) {
        let entries = std::fs::read_dir(&self.folder_path).into_iter().flatten().flatten();
        let mut light_files: Vec<(SystemTime, u64, PathBuf)> = entries
            .filter(|entry| is_light_file(&entry.path()) && !is_being_written(entry))
            .filter_map(|entry| {
                let file_facts = entry.metadata().ok()?;
                Some((file_facts.modified().ok()?, file_facts.len(), entry.path()))
            })
            .collect();
        light_files.sort();
        let mut total_byte_count: u64 = light_files.iter().map(|(_, file_byte_count, _)| file_byte_count).sum();
        for (_, file_byte_count, file_path) in light_files {
            if total_byte_count <= allowed_byte_count {
                break;
            }
            if std::fs::remove_file(&file_path).is_ok() {
                total_byte_count -= file_byte_count;
            }
        }
    }
}

/// None: the file is not what its name says. It is read twice, as `parts` are the GPU's own buffers: a damaged file
/// must not leave anything there.
fn read_light(
    light_file: &mut File,
    light_hash: [u64; 2],
    has_all_passes: bool,
    parts: &mut [&mut [u8]],
) -> std::io::Result<Option<u64>> {
    let part_sizes: Vec<usize> = parts.iter().map(|part| part.len()).collect();
    let mut file_head_in_file = vec![0u8; FILE_MARK.len() + 8 * (HEAD_NUMBER_COUNT + part_sizes.len())];
    light_file.read_exact(&mut file_head_in_file)?;
    let number_in_head = |number_index: usize| {
        let start = FILE_MARK.len() + number_index * 8;
        u64::from_le_bytes(file_head_in_file[start..start + 8].try_into().unwrap())
    };
    let (finished_light_checksum, content_checksum) = (number_in_head(3), [number_in_head(4), number_in_head(5)]);
    let light_file_facts = LightFileFacts {
        has_all_passes,
        finished_light_checksum,
    };
    if file_head_in_file != file_head(light_hash, &light_file_facts, &part_sizes, content_checksum) {
        return Ok(None);
    }
    let mut checksum_of_read_parts = Checksum::new();
    for part_size in &part_sizes {
        let mut part = vec![0u8; *part_size];
        light_file.read_exact(&mut part)?;
        checksum_of_read_parts.add_part("", &part);
    }
    let is_at_end = light_file.read(&mut [0u8; 1])? == 0;
    if checksum_of_read_parts.finish() != content_checksum || !is_at_end {
        return Ok(None);
    }
    light_file.seek(SeekFrom::Start(file_head_in_file.len() as u64))?;
    for part in parts {
        light_file.read_exact(part)?;
    }
    Ok(Some(finished_light_checksum))
}

fn is_light_file(file_path: &Path) -> bool {
    let mut first_bytes = [0u8; 8];
    file_path.extension().is_some_and(|extension| extension == "zcache")
        && File::open(file_path)
            .and_then(|mut file| file.read_exact(&mut first_bytes))
            .is_ok()
        && &first_bytes == FILE_MARK
}

/// Another process may be writing it now. One untouched for an hour was left by a run that was stopped.
fn is_being_written(entry: &std::fs::DirEntry) -> bool {
    const LEFT_BEHIND: Duration = Duration::from_secs(3600);
    let untouched_for = || entry.metadata().ok()?.modified().ok()?.elapsed().ok();
    entry.file_name().to_string_lossy().starts_with("part-")
        && untouched_for().is_none_or(|duration| duration.as_secs() <= LEFT_BEHIND.as_secs())
}
