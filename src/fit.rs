//! Does the shot fit into the memory? Asked once, when the light points are laid out: from then on nearly all sizes are known, and nothing large but the geometry and the
//! textures is there yet. Apple's page on `recommendedMaxWorkingSetSize`: about what the GPU can use "without affecting its runtime performance". So more than that is slow, not
//! impossible: a warning. An error only for what no Mac can do: one buffer over `maxBufferLength`, or more in use at the same time than the Mac has memory.
use objc2_metal::MTLDevice;

pub(crate) struct Need {
    pub points: usize,
    /// passes of light, and light slots of their own
    pub npass: usize,
    pub nslots: usize,
    /// triangles as they stand in the scene, all still objects together
    pub placed: usize,
    pub pixels: usize,
    pub tween: bool,
    /// something moves or changes: the light of several moments is kept
    pub moving: bool,
    /// the lists of later rays are in use (types.rs, LATER_BYTES)
    pub later: bool,
}
/// Bytes a light point: position, passes, sun, slots (twice), lamps, what was seen.
fn point(n: &Need) -> usize {
    let s = n.nslots;
    16 + 8 * n.npass + 8 + 8 * s * n.npass.saturating_sub(1).clamp(1, 3) + 8 * (s + 1) + 8 + if s > 0 { 8 } else { 0 } + 3
}
/// Says what the shot needs and what there is; an error if it surely cannot fit.
pub(crate) fn check(dev: &objc2::runtime::ProtocolObject<dyn MTLDevice>, n: &Need) -> Result<(), String> {
    let gb = |b: usize| b as f64 / (1u64 << 30) as f64;
    let now = dev.currentAllocatedSize();
    let points = n.points * point(n);
    // measured on four scenes: the program with Metal's own part; the light of other moments; the merged structures and what makes them; the pixels
    let px = match (n.later, n.tween) { (false, false) => 555, (false, true) => 940, (true, false) => 1130, (true, true) => 1200 };
    let need = (1757 << 20) + now + points + if n.moving { n.points * 120 } else { 0 } + n.placed * 164 + n.pixels * px;
    // (a picture full of glass leaves twice as many rays for later: nobody knows before it is drawn)
    let most = need + if n.later { n.pixels * 1200 } else { 0 };
    // (REEVEE_FIT_TEST=GPU,MAC,PIECE in GB: a smaller Mac, to test this)
    let test: Vec<f64> = std::env::var("REEVEE_FIT_TEST").map_or(vec![], |v| v.split(',').filter_map(|x| x.parse().ok()).collect());
    let or = |k: usize, real: usize| test.get(k).map_or(real, |g| (g * (1u64 << 30) as f64) as usize);
    let (good, piece) = (or(0, dev.recommendedMaxWorkingSetSize() as usize), or(2, dev.maxBufferLength()));
    let mac = or(1, objc2_foundation::NSProcessInfo::processInfo().physicalMemory() as usize);
    let less = "Fewer light points help (--texel larger, --cache-budget smaller), or a smaller --res";
    if crate::book::level() > 0 {
        eprintln!("fit: now {now}, points {} x {}, placed {}, pixels {}, tween {}, moving {}, later {}", n.points, point(n), n.placed, n.pixels, n.tween, n.moving, n.later);
    }
    // the largest single one: the sun's and lamps' slots
    let one = n.points * 8 * (n.nslots * n.npass.saturating_sub(1).clamp(1, 3)).max(n.nslots + 1).max(2);
    if one > piece {
        return Err(format!("the light points need {:.1} GB in one piece, and this GPU gives up to {:.1} GB. {less}", gb(one), gb(piece)));
    }
    // (surely: only what is there already and the light points, which stay to the end)
    if now + points > mac {
        return Err(format!("the geometry, the textures and the light points alone need {:.1} GB, and this Mac has {:.1} GB. {less}", gb(now + points), gb(mac)));
    }
    let about = if gb(most) - gb(need) < 0.5 { format!("{:.1}", gb(most)) } else { format!("{:.1} to {:.1}", gb(need), gb(most)) };
    let (warn, slow) = if most > good { ("warning: ", format!(". That may not fit, or be very slow. {less}")) } else { ("", String::new()) };
    eprintln!("{warn}memory: this shot needs about {about} GB, and {:.1} GB are available to the GPU{slow}", gb(good));
    Ok(())
}
