//! Per-process limit for a visible native test run. No change to GPU memory,
//! guest addressing, process commit, shader preparation or other windows.
use std::io;
use windows_sys::Win32::System::Memory::{
    GetProcessWorkingSetSizeEx, QUOTA_LIMITS_HARDWS_MAX_ENABLE, SetProcessWorkingSetSizeEx,
};
use windows_sys::Win32::System::Threading::GetCurrentProcess;

const MIB: usize = 1 << 20;

fn request(visible_live: bool, setting: Option<&std::ffi::OsStr>) -> io::Result<Option<usize>> {
    let Some(value) = setting.filter(|_| visible_live) else { return Ok(None) };
    value.to_str().and_then(|s| s.parse::<usize>().ok())
        .filter(|&mib| mib > 0)
        .and_then(|mib| mib.checked_mul(MIB))
        .map(Some)
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "invalid DS_LIVE_WINDOW_RAM_MIB"))
}

fn limits() -> io::Result<(usize, usize, u32)> {
    let (mut min, mut max, mut flags) = (0, 0, 0);
    // SAFETY: only query the current process. All three pointers are valid for this call.
    if unsafe { GetProcessWorkingSetSizeEx(GetCurrentProcess(), &mut min, &mut max, &mut flags) } == 0 {
        return Err(io::Error::last_os_error());
    }
    Ok((min, max, flags))
}

pub(crate) fn apply(visible_live: bool) -> io::Result<Option<usize>> {
    let Some(bytes) = request(visible_live, std::env::var_os("DS_LIVE_WINDOW_RAM_MIB").as_deref())?
        else { return Ok(None) };
    let (min, max, flags) = limits()?;
    // Never raise a stricter inherited hard limit.
    if flags & QUOTA_LIMITS_HARDWS_MAX_ENABLE != 0 && max <= bytes {
        return Ok(Some(max));
    }
    if min > bytes {
        return Err(io::Error::new(io::ErrorKind::InvalidInput, "window cap is below the existing minimum"));
    }
    // SAFETY: set only this process's quota. No timer, trimming thread or allocation in the frame loop.
    if unsafe { SetProcessWorkingSetSizeEx(GetCurrentProcess(), min, bytes, QUOTA_LIMITS_HARDWS_MAX_ENABLE) } == 0 {
        return Err(io::Error::last_os_error());
    }
    let (_, actual, active) = limits()?;
    if active & QUOTA_LIMITS_HARDWS_MAX_ENABLE == 0 || actual == 0 || actual > bytes {
        return Err(io::Error::other("Windows did not confirm the hard window RAM limit"));
    }
    Ok(Some(actual))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn window_ram_applies_only_to_requested_live_windows() {
        assert_eq!(request(true, Some("8192".as_ref())).unwrap(), Some(8usize << 30));
        assert_eq!(request(false, Some("8192".as_ref())).unwrap(), None);
        assert_eq!(request(true, None).unwrap(), None);
        for value in ["0", "8GB", "-1", "", "18446744073709551615"] {
            assert!(request(true, Some(value.as_ref())).is_err());
        }
    }
}
