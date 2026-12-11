//! The vendors' libraries: each loaded from the upscalers folder by its full path (the libraries
//! it loads in turn found beside it), and only once its Authenticode signature verifies and its
//! signer is its vendor (`signer`). `DS_UPSCALER_UNSIGNED=1` skips the check, for development
//! copies only.

use std::os::windows::ffi::OsStrExt;
use std::path::{Path, PathBuf};
use windows_sys::Win32::Foundation::HMODULE;

/// A loaded library, kept for the run (never freed: its contexts and the driver's work may still
/// use it at exit).
pub struct Lib {
    h: HMODULE,
    pub path: PathBuf,
    /// Its signer's name (or why it was not checked).
    pub signer: String,
}

// SAFETY: a module handle is a process-wide value; the library's functions are called under
// each SDK's own rules.
unsafe impl Send for Lib {}
unsafe impl Sync for Lib {}

fn wide(p: &Path) -> Vec<u16> {
    p.as_os_str().encode_wide().chain(std::iter::once(0)).collect()
}

impl Lib {
    /// `path` loaded if its signer's name holds one of `vendors` (each a part of the name, as
    /// "NVIDIA Corporation" holds "NVIDIA").
    pub fn load(path: &Path, vendors: &[&str]) -> Result<Lib, String> {
        if !path.is_file() {
            return Err(format!("{} is not there", path.display()));
        }
        let signer = if std::env::var("DS_UPSCALER_UNSIGNED").ok().as_deref() == Some("1") {
            "not checked (DS_UPSCALER_UNSIGNED=1)".to_string()
        } else {
            let who = signer(path)?;
            if !vendors.iter().any(|v| who.contains(v)) {
                return Err(format!("{} is signed by {who}, not by {}", path.display(), vendors.join(" or ")));
            }
            who
        };
        use windows_sys::Win32::System::LibraryLoader::{LOAD_WITH_ALTERED_SEARCH_PATH, LoadLibraryExW};
        let w = wide(path);
        // SAFETY: a NUL-terminated wide path; the library's own initialization runs here.
        let h = unsafe { LoadLibraryExW(w.as_ptr(), std::ptr::null_mut(), LOAD_WITH_ALTERED_SEARCH_PATH) };
        if h.is_null() {
            // SAFETY: reads this thread's last error.
            let e = unsafe { windows_sys::Win32::Foundation::GetLastError() };
            return Err(format!("{} could not be loaded (Windows error {e})", path.display()));
        }
        Ok(Lib { h, path: path.to_path_buf(), signer })
    }

    /// The library's import of `name` from `dll` (the slot in its import address table) pointed
    /// at `with`: the address it held.
    ///
    /// # Safety
    /// `with` is a function with the import's signature; the slot is changed by one aligned store
    /// (a call through it meanwhile takes the old address or the new).
    pub unsafe fn patch_import(&self, dll: &str, name: &str, with: usize) -> Result<usize, String> {
        // SAFETY: the caller's promise; the module is loaded for the run.
        unsafe { patch_module_import(self.h, &self.path, dll, name, with) }
    }

    /// The function `name` as the function pointer type `F` (the caller's declaration must be
    /// the library's).
    pub fn sym<F: Copy>(&self, name: &str) -> Result<F, String> {
        assert_eq!(std::mem::size_of::<F>(), std::mem::size_of::<usize>());
        let c = std::ffi::CString::new(name).map_err(|e| e.to_string())?;
        // SAFETY: a NUL-terminated name in a loaded module.
        let p = unsafe { windows_sys::Win32::System::LibraryLoader::GetProcAddress(self.h, c.as_ptr() as *const u8) };
        match p {
            // SAFETY: F is a function pointer type of the pointer's size (asserted above).
            Some(f) => Ok(unsafe { std::mem::transmute_copy::<_, F>(&f) }),
            None => Err(format!("{} has no {name}", self.path.display())),
        }
    }
}

/// The import of `name` from `dll` of the module `h` (loaded from `path`; the slot in its import
/// address table) pointed at `with`: the address it held.
///
/// # Safety
/// `h` is a loaded 64-bit module that stays loaded; `with` is a function with the import's
/// signature; the slot is changed by one aligned store (a call through it meanwhile takes the old
/// address or the new).
pub unsafe fn patch_module_import(h: HMODULE, path: &Path, dll: &str, name: &str, with: usize) -> Result<usize, String> {
    use windows_sys::Win32::System::Memory::{PAGE_PROTECTION_FLAGS, PAGE_READWRITE, VirtualProtect};
    let base = h as *const u8;
    // SAFETY: reads inside the loaded image's headers and import tables, whose offsets the
    // image itself gives.
    let rd32 = |o: usize| unsafe { (base.add(o) as *const u32).read_unaligned() } as usize;
    let rd64 = |o: usize| unsafe { (base.add(o) as *const u64).read_unaligned() };
    let cstr = |o: usize| unsafe { std::ffi::CStr::from_ptr(base.add(o) as *const std::ffi::c_char) };
    let nt = rd32(0x3c);
    if rd32(nt) != 0x4550 || rd32(nt + 24) & 0xffff != 0x20b {
        return Err(format!("{} is not a 64-bit image", path.display()));
    }
    // (The optional header's data directory 1: the import descriptors.)
    let mut d = rd32(nt + 24 + 112 + 8);
    if d == 0 {
        return Err(format!("{} has no import table", path.display()));
    }
    while rd32(d + 12) != 0 {
        if cstr(rd32(d + 12)).to_string_lossy().eq_ignore_ascii_case(dll) {
            let (names, slots) = (if rd32(d) != 0 { rd32(d) } else { rd32(d + 16) }, rd32(d + 16));
            let mut i = 0;
            loop {
                let e = rd64(names + 8 * i);
                if e == 0 {
                    return Err(format!("{} imports no {name} from {dll}", path.display()));
                }
                // (By name: the hint's two bytes, then the name.)
                if e >> 63 == 0 && cstr((e & 0x7fff_ffff) as usize + 2).to_bytes() == name.as_bytes() {
                    // SAFETY: the slot is the image's own, 8 bytes, made writable around the
                    // store and given its protection back.
                    unsafe {
                        let slot = base.add(slots + 8 * i) as *mut usize;
                        let mut prot: PAGE_PROTECTION_FLAGS = 0;
                        if VirtualProtect(slot as *const std::ffi::c_void, 8, PAGE_READWRITE, &mut prot) == 0 {
                            return Err(format!("{}'s import slot of {name} could not be made writable", path.display()));
                        }
                        let old = std::ptr::read_volatile(slot);
                        std::ptr::write_volatile(slot, with);
                        let mut was: PAGE_PROTECTION_FLAGS = 0;
                        VirtualProtect(slot as *const std::ffi::c_void, 8, prot, &mut was);
                        return Ok(old);
                    }
                }
                i += 1;
            }
        }
        d += 20;
    }
    Err(format!("{} imports nothing from {dll}", path.display()))
}

/// The module `name` loaded in this process from `dir` (a library a vendor's library loaded from
/// the upscalers folder): its handle, or why not.
pub fn module_in(dir: &Path, name: &str) -> Result<HMODULE, String> {
    use windows_sys::Win32::System::LibraryLoader::{GetModuleFileNameW, GetModuleHandleW};
    let w: Vec<u16> = std::ffi::OsStr::new(name).encode_wide().chain(std::iter::once(0)).collect();
    // SAFETY: a NUL-terminated wide name; the handle is not freed by this call.
    let h = unsafe { GetModuleHandleW(w.as_ptr()) };
    if h.is_null() {
        return Err(format!("{name} is not loaded"));
    }
    let mut buf = vec![0u16; 1024];
    // SAFETY: the buffer's length in characters.
    let n = unsafe { GetModuleFileNameW(h, buf.as_mut_ptr(), buf.len() as u32) } as usize;
    let at = PathBuf::from(String::from_utf16_lossy(&buf[..n.min(buf.len())]));
    let want = dir.join(name);
    let same = |a: &Path, b: &Path| a.to_string_lossy().replace('/', "\\").eq_ignore_ascii_case(&b.to_string_lossy().replace('/', "\\"));
    if !same(&at, &want) && !(at.canonicalize().ok().zip(want.canonicalize().ok()).is_some_and(|(a, b)| a == b)) {
        return Err(format!("{name} is loaded from {}, not {}", at.display(), want.display()));
    }
    Ok(h)
}

/// The name of the signer of `path`'s Authenticode signature, once WinVerifyTrust finds the
/// signature valid and its chain trusted (no revocation check: offline PCs play too).
pub fn signer(path: &Path) -> Result<String, String> {
    use windows_sys::Win32::Security::Cryptography::{CERT_NAME_SIMPLE_DISPLAY_TYPE, CertGetNameStringW};
    use windows_sys::Win32::Security::WinTrust::{
        WINTRUST_ACTION_GENERIC_VERIFY_V2, WINTRUST_DATA, WINTRUST_DATA_0, WINTRUST_FILE_INFO, WTD_CHOICE_FILE, WTD_REVOKE_NONE, WTD_STATEACTION_CLOSE, WTD_STATEACTION_VERIFY, WTD_UI_NONE,
        WTHelperGetProvSignerFromChain, WTHelperProvDataFromStateData, WinVerifyTrust,
    };
    let w = wide(path);
    let mut file = WINTRUST_FILE_INFO { cbStruct: std::mem::size_of::<WINTRUST_FILE_INFO>() as u32, pcwszFilePath: w.as_ptr(), ..Default::default() };
    let mut data = WINTRUST_DATA {
        cbStruct: std::mem::size_of::<WINTRUST_DATA>() as u32,
        dwUIChoice: WTD_UI_NONE,
        fdwRevocationChecks: WTD_REVOKE_NONE,
        dwUnionChoice: WTD_CHOICE_FILE,
        Anonymous: WINTRUST_DATA_0 { pFile: &mut file },
        dwStateAction: WTD_STATEACTION_VERIFY,
        ..Default::default()
    };
    let mut action = WINTRUST_ACTION_GENERIC_VERIFY_V2;
    // SAFETY: the structures above live through both calls; the state is closed below.
    let r = unsafe { WinVerifyTrust(std::ptr::null_mut(), &mut action, &mut data as *mut _ as *mut core::ffi::c_void) };
    let mut name = None;
    if r == 0 {
        // SAFETY: the provider data of the verification just made, read before it is closed.
        unsafe {
            let pd = WTHelperProvDataFromStateData(data.hWVTStateData);
            if !pd.is_null() {
                let sg = WTHelperGetProvSignerFromChain(pd, 0, 0, 0);
                if !sg.is_null() && (*sg).csCertChain > 0 && !(*sg).pasCertChain.is_null() {
                    let cert = (*(*sg).pasCertChain).pCert;
                    if !cert.is_null() {
                        let mut buf = [0u16; 256];
                        let n = CertGetNameStringW(cert, CERT_NAME_SIMPLE_DISPLAY_TYPE, 0, std::ptr::null(), buf.as_mut_ptr(), buf.len() as u32);
                        if n > 1 {
                            name = Some(String::from_utf16_lossy(&buf[..n as usize - 1]));
                        }
                    }
                }
            }
        }
    }
    data.dwStateAction = WTD_STATEACTION_CLOSE;
    // SAFETY: closes the state the verification opened.
    unsafe { WinVerifyTrust(std::ptr::null_mut(), &mut action, &mut data as *mut _ as *mut core::ffi::c_void) };
    if r != 0 {
        return Err(format!("{} has no valid signature (WinVerifyTrust {:#x})", path.display(), r as u32));
    }
    name.ok_or_else(|| format!("{}: its signer's name could not be read", path.display()))
}
