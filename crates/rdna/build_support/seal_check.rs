//! Required host seal check. Both build scripts use this module, including in release.
#![allow(dead_code)]

use proc_macro2::{Span, TokenStream, TokenTree};
use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use syn::parse::{Parse, ParseStream};
use syn::spanned::Spanned;
use syn::visit::{self, Visit};
use syn::{Attribute, BinOp, Expr, Item, Lit, LitStr, Macro, Meta, Pat, Stmt, Token, Type};

use super::registry::{self, BranchBinding, ExpectedOutcome, SiteOwner};

pub const CATALOGUE: &str = "crates/runtime/src/gpu/native_frame/issue/allwhy/catalogue";
const FAMILIES: &[&str] = &[
    "wifcomp", "wifdraw", "wifimg", "wifrange", "wiftrans", "example",
];
const ROOTS: &[(&str, &str)] = &[
    ("rdna", "crates/rdna/src/lib.rs"),
    ("dsport", "crates/runtime/src/main.rs"),
];

#[derive(Clone, Debug)]
struct Location {
    file: String,
    module: String,
    function: String,
    span: (usize, usize),
}

impl Location {
    fn is_owner(&self, owner: SiteOwner<'_>) -> bool {
        self.file == owner.file && self.function == owner.function
    }

    fn code(&self, id: &str) -> String {
        let (line, column) = self.span;
        format!(
            "Site {{ id: {id:?}, module: {:?}, file: {:?}, line: {line}, column: {column} }}",
            self.module, self.file,
        )
    }
}

#[derive(Default)]
struct Index {
    branches: BTreeMap<String, Location>,
    consumers: BTreeMap<String, Location>,
}

struct Arguments {
    policy: Type,
    handle: Expr,
    id: LitStr,
    result: Expr,
}

impl Parse for Arguments {
    fn parse(input: ParseStream<'_>) -> syn::Result<Self> {
        let policy = input.parse()?;
        input.parse::<Token![,]>()?;
        let handle = input.parse()?;
        input.parse::<Token![,]>()?;
        let id = input.parse()?;
        input.parse::<Token![,]>()?;
        let result = input.parse()?;
        if !input.is_empty() {
            input.parse::<Token![,]>()?;
        }
        Ok(Self {
            policy,
            handle,
            id,
            result,
        })
    }
}

fn ident(path: &syn::Path) -> &str {
    if path.is_ident("test") {
        "test"
    } else if path.is_ident("cfg") {
        "cfg"
    } else if path.is_ident("cfg_attr") {
        "cfg_attr"
    } else {
        ""
    }
}

fn contains_name(tokens: TokenStream, predicate: fn(&str) -> bool) -> bool {
    tokens.into_iter().any(|token| match token {
        TokenTree::Ident(name) => predicate(&name.to_string()),
        TokenTree::Group(group) => contains_name(group.stream(), predicate),
        _ => false,
    })
}

fn contains_marker_call(tokens: TokenStream) -> bool {
    let tokens: Vec<_> = tokens.into_iter().collect();
    tokens.iter().enumerate().any(|(index, token)| match token {
        TokenTree::Ident(name) if bridge(&name.to_string()) => true,
        TokenTree::Ident(name) if name == "include" => {
            matches!(tokens.get(index + 1), Some(TokenTree::Punct(bang)) if bang.as_char() == '!')
        }
        TokenTree::Ident(name) if marker(&name.to_string()) => {
            matches!(tokens.get(index + 1), Some(TokenTree::Punct(bang)) if bang.as_char() == '!')
                || (index >= 2
                    && tokens[index - 2..index].iter().all(
                        |part| matches!(part, TokenTree::Punct(colon) if colon.as_char() == ':'),
                    ))
        }
        TokenTree::Group(group) => contains_marker_call(group.stream()),
        _ => false,
    })
}

fn guarded(attrs: &[Attribute]) -> bool {
    attrs.iter().any(|attr| match ident(attr.path()) {
        "test" => true,
        "cfg" | "cfg_attr" => match &attr.meta {
            Meta::List(list) => contains_name(list.tokens.clone(), |name| name == "test"),
            _ => false,
        },
        _ => false,
    })
}

fn marker(name: &str) -> bool {
    matches!(name, "decide" | "consume_decision") || bridge(name)
}

fn bridge(name: &str) -> bool {
    name.starts_with("__seal_") || name == "stage_table_probe_readback"
}

fn prohibited_file(file: &str) -> bool {
    file.split('/').any(|name| {
        matches!(
            name,
            "what_if" | "what_if.rs" | "tests" | "test" | "survey" | "survey.rs"
        ) || name.starts_with("witness_")
            || name.starts_with("survey_")
            || name.ends_with("_survey.rs")
            || name.ends_with("_tests.rs")
            || name.contains("fixture")
            || name.ends_with("tests")
    })
}

/// What scanning one file did to the validator, in visit order. It is a function of the file's bytes and the four
/// values of `Key`; the one disk probe (`flat`) is replayed, never cached.
enum Effect {
    Error(String),
    Site { branch: bool, id: String, location: Location, duplicate: String },
    Read { file: String, module: String, dir: PathBuf, blocked: bool },
    Module { flat: Option<PathBuf>, file: PathBuf, module: String, dir: PathBuf, blocked: bool, escape: String },
}

struct Key<'a> {
    file: &'a str,
    module: &'a str,
    dir: &'a str,
    blocked: bool,
}

fn scan(file: &str, module: &str, module_dir: &Path, blocked: bool, source: &str) -> Vec<Effect> {
    let mut effects = Vec::new();
    match syn::parse_file(source) {
        Ok(syntax) => {
            let blocked = blocked || prohibited_file(file) || guarded(&syntax.attrs);
            let mut scanner = Scanner {
                effects: &mut effects,
                file: file.to_owned(),
                module: module.to_owned(),
                module_dir: module_dir.to_path_buf(),
                blocked,
                position: Position::Other,
                function: String::new(),
                parameters: Vec::new(),
                in_decision_arm: false,
                guard_seen: false,
                implementation: None,
                inline_depth: 0,
            };
            scanner.visit_file(&syntax);
        }
        Err(error) => effects.push(Effect::Error(format!("{file}: Rust syntax: {error}"))),
    }
    effects
}

/// Per-file scan results kept in OUT_DIR. An entry is replayed only when the scanner executable that wrote it is
/// byte-identical to the running one and the entry holds the same key and the same source bytes.
struct Cache {
    dir: PathBuf,
}

impl Cache {
    fn open(out: &Path) -> Option<Self> {
        let exe = std::fs::read(std::env::current_exe().ok()?).ok()?;
        let dir = out.join("seal_scan");
        let identity = dir.join("scanner.exe");
        if std::fs::read(&identity).ok().as_deref() != Some(exe.as_slice()) {
            if dir.exists() {
                std::fs::remove_dir_all(&dir).ok()?;
            }
            std::fs::create_dir_all(&dir).ok()?;
            std::fs::write(&identity, &exe).ok()?;
        }
        Some(Self { dir })
    }

    fn path(&self, key: &Key<'_>) -> PathBuf {
        use std::hash::{Hash, Hasher};
        let mut hasher = std::collections::hash_map::DefaultHasher::new();
        (key.file, key.module, key.dir, key.blocked).hash(&mut hasher);
        self.dir.join(format!("{:016x}.bin", hasher.finish()))
    }

    fn load(&self, key: &Key<'_>, source: &str) -> Option<Vec<Effect>> {
        let bytes = std::fs::read(self.path(key)).ok()?;
        let mut reader = Reader(&bytes);
        let same = reader.bytes()? == key.file.as_bytes()
            && reader.bytes()? == key.module.as_bytes()
            && reader.bytes()? == key.dir.as_bytes()
            && reader.bytes()? == &[key.blocked as u8][..]
            && reader.bytes()? == source.as_bytes();
        if !same {
            return None;
        }
        let body = reader.bytes()?;
        let digest = reader.take(8)?;
        if !reader.0.is_empty() || digest != fingerprint(body) {
            return None;
        }
        let mut reader = Reader(body);
        let count = reader.number()?;
        let mut effects = Vec::new();
        for _ in 0..count {
            effects.push(match reader.byte()? {
                0 => Effect::Error(reader.string()?),
                1 => Effect::Site {
                    branch: reader.flag()?,
                    id: reader.string()?,
                    location: Location {
                        file: reader.string()?,
                        module: reader.string()?,
                        function: reader.string()?,
                        span: (reader.number()?, reader.number()?),
                    },
                    duplicate: reader.string()?,
                },
                2 => Effect::Read {
                    file: reader.string()?,
                    module: reader.string()?,
                    dir: reader.string()?.into(),
                    blocked: reader.flag()?,
                },
                3 => Effect::Module {
                    flat: match reader.byte()? {
                        0 => None,
                        1 => Some(reader.string()?.into()),
                        _ => return None,
                    },
                    file: reader.string()?.into(),
                    module: reader.string()?,
                    dir: reader.string()?.into(),
                    blocked: reader.flag()?,
                    escape: reader.string()?,
                },
                _ => return None,
            });
        }
        reader.0.is_empty().then_some(effects)
    }

    fn store(&self, key: &Key<'_>, source: &str, effects: &[Effect]) {
        if let Some(bytes) = encode(key, source, effects) {
            let path = self.path(key);
            let temp = path.with_extension("tmp");
            if std::fs::write(&temp, bytes).is_ok() && std::fs::rename(&temp, &path).is_err() {
                let _ = std::fs::remove_file(&temp);
            }
        }
    }
}

/// Digest of an entry's stored effects, checked before any of them is decoded. It catches damaged entries, not
/// forgery: OUT_DIR is as trusted as the generated seal files. `DefaultHasher::new` is keyed identically in every
/// instance, and an entry is only read by the executable that wrote it.
fn fingerprint(body: &[u8]) -> [u8; 8] {
    use std::hash::Hasher;
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    hasher.write(body);
    hasher.finish().to_le_bytes()
}

fn put_number(out: &mut Vec<u8>, number: usize) {
    out.extend_from_slice(&(number as u64).to_le_bytes());
}

fn put(out: &mut Vec<u8>, bytes: &[u8]) {
    put_number(out, bytes.len());
    out.extend_from_slice(bytes);
}

fn encode(key: &Key<'_>, source: &str, effects: &[Effect]) -> Option<Vec<u8>> {
    let mut head = Vec::new();
    for part in [key.file.as_bytes(), key.module.as_bytes(), key.dir.as_bytes(), &[key.blocked as u8][..], source.as_bytes()] {
        put(&mut head, part);
    }
    let mut out = Vec::new();
    put_number(&mut out, effects.len());
    for effect in effects {
        match effect {
            Effect::Error(text) => {
                out.push(0);
                put(&mut out, text.as_bytes());
            }
            Effect::Site { branch, id, location, duplicate } => {
                out.push(1);
                out.push(*branch as u8);
                for text in [id, &location.file, &location.module, &location.function] {
                    put(&mut out, text.as_bytes());
                }
                put_number(&mut out, location.span.0);
                put_number(&mut out, location.span.1);
                put(&mut out, duplicate.as_bytes());
            }
            Effect::Read { file, module, dir, blocked } => {
                out.push(2);
                put(&mut out, file.as_bytes());
                put(&mut out, module.as_bytes());
                put(&mut out, dir.to_str()?.as_bytes());
                out.push(*blocked as u8);
            }
            Effect::Module { flat, file, module, dir, blocked, escape } => {
                out.push(3);
                match flat {
                    Some(flat) => {
                        out.push(1);
                        put(&mut out, flat.to_str()?.as_bytes());
                    }
                    None => out.push(0),
                }
                put(&mut out, file.to_str()?.as_bytes());
                put(&mut out, module.as_bytes());
                put(&mut out, dir.to_str()?.as_bytes());
                out.push(*blocked as u8);
                put(&mut out, escape.as_bytes());
            }
        }
    }
    put(&mut head, &out);
    head.extend_from_slice(&fingerprint(&out));
    Some(head)
}

struct Reader<'a>(&'a [u8]);

impl<'a> Reader<'a> {
    fn take(&mut self, len: usize) -> Option<&'a [u8]> {
        let (head, tail) = self.0.split_at_checked(len)?;
        self.0 = tail;
        Some(head)
    }

    fn byte(&mut self) -> Option<u8> {
        Some(self.take(1)?[0])
    }

    fn number(&mut self) -> Option<usize> {
        usize::try_from(u64::from_le_bytes(self.take(8)?.try_into().ok()?)).ok()
    }

    fn flag(&mut self) -> Option<bool> {
        match self.byte()? {
            0 => Some(false),
            1 => Some(true),
            _ => None,
        }
    }

    fn bytes(&mut self) -> Option<&'a [u8]> {
        let len = self.number()?;
        self.take(len)
    }

    fn string(&mut self) -> Option<String> {
        String::from_utf8(self.bytes()?.to_vec()).ok()
    }
}

struct Validator<'a> {
    workspace: &'a Path,
    cache: Option<Cache>,
    parsed: BTreeSet<(String, String)>,
    visited_files: BTreeSet<String>,
    active_files: BTreeSet<String>,
    errors: Vec<String>,
    sites: Index,
}

impl<'a> Validator<'a> {
    fn new(workspace: &'a Path) -> Self {
        Self {
            workspace,
            cache: None,
            parsed: BTreeSet::new(),
            visited_files: BTreeSet::new(),
            active_files: BTreeSet::new(),
            errors: Vec::new(),
            sites: Index::default(),
        }
    }

    fn read_module(&mut self, path: &Path, module: String, module_dir: PathBuf, blocked: bool) {
        let relative = clean_relative(path);
        if !self.active_files.insert(relative.clone()) {
            self.errors
                .push(format!("{relative}: seal module/include cycle"));
            return;
        }
        self.visited_files.insert(relative.clone());
        if self.parsed.insert((relative.clone(), module.clone())) {
            match std::fs::read_to_string(self.workspace.join(path)) {
                Ok(source) => {
                    self.read_source(relative.clone(), module, module_dir, blocked, &source)
                }
                Err(error) => self
                    .errors
                    .push(format!("{relative}: cannot read module: {error}")),
            }
        }
        self.active_files.remove(&relative);
    }

    fn read_source(
        &mut self,
        file: String,
        module: String,
        module_dir: PathBuf,
        blocked: bool,
        source: &str,
    ) {
        let key = module_dir.to_str().map(|dir| Key { file: &file, module: &module, dir, blocked });
        let cache = self.cache.as_ref().zip(key.as_ref());
        let effects = match cache.and_then(|(cache, key)| cache.load(key, source)) {
            Some(effects) => effects,
            None => {
                let effects = scan(&file, &module, &module_dir, blocked, source);
                if let Some((cache, key)) = cache {
                    cache.store(key, source, &effects);
                }
                effects
            }
        };
        self.apply(effects);
    }

    fn apply(&mut self, effects: Vec<Effect>) {
        for effect in effects {
            match effect {
                Effect::Error(text) => self.errors.push(text),
                Effect::Site { branch, id, location, duplicate } => {
                    let map = if branch {
                        &mut self.sites.branches
                    } else {
                        &mut self.sites.consumers
                    };
                    if map.insert(id, location).is_some() {
                        self.errors.push(duplicate);
                    }
                }
                Effect::Read { file, module, dir, blocked } => {
                    self.read_module(Path::new(&file), module, dir, blocked)
                }
                Effect::Module { flat, file, module, dir, blocked, escape } => {
                    let file = match flat {
                        Some(flat) if self.workspace.join(&flat).is_file() => flat,
                        _ => file,
                    };
                    let clean = clean_relative(&file);
                    if clean.starts_with("crates/") {
                        self.read_module(Path::new(&clean), module, dir, blocked);
                    } else {
                        self.errors.push(escape);
                    }
                }
            }
        }
    }
}

fn clean_relative(path: &Path) -> String {
    let mut parts = Vec::new();
    for segment in path.components() {
        match segment {
            std::path::Component::CurDir => {}
            std::path::Component::ParentDir if parts.last().is_some_and(|p| *p != "..") => {
                parts.pop();
            }
            part => parts.push(part.as_os_str().to_str().expect("UTF-8 source path")),
        }
    }
    parts.join("/")
}

struct Scanner<'a> {
    effects: &'a mut Vec<Effect>,
    file: String,
    module: String,
    module_dir: PathBuf,
    blocked: bool,
    position: Position,
    function: String,
    parameters: Vec<syn::Ident>,
    in_decision_arm: bool,
    guard_seen: bool,
    implementation: Option<String>,
    inline_depth: usize,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Position {
    Return,
    Bind,
    Adopt,
    Other,
}

impl Position {
    fn operand(self) -> Self {
        match self {
            Self::Return | Self::Bind | Self::Adopt => Self::Adopt,
            Self::Other => Self::Other,
        }
    }
}

impl Scanner<'_> {
    fn message(&self, span: Span, message: impl std::fmt::Display) -> String {
        let pos = span.start();
        format!("{}:{}:{}: {message}", self.file, pos.line, pos.column + 1)
    }

    fn error(&mut self, span: Span, message: impl std::fmt::Display) {
        let text = self.message(span, message);
        self.effects.push(Effect::Error(text));
    }

    fn scoped(&mut self, blocked: bool, visit: impl FnOnce(&mut Self)) {
        let previous = self.blocked;
        self.blocked |= blocked;
        visit(self);
        self.blocked = previous;
    }

    fn expression(&mut self, expression: &Expr, position: Position) {
        let previous = std::mem::replace(&mut self.position, position);
        self.visit_expr(expression);
        self.position = previous;
    }

    fn block(&mut self, block: &syn::Block, position: Position) {
        for (index, statement) in block.stmts.iter().enumerate() {
            let tail = if index + 1 == block.stmts.len() {
                position
            } else {
                Position::Other
            };
            match statement {
                Stmt::Expr(expression, semi) => self.expression(
                    expression,
                    if semi.is_none() { tail } else { Position::Other },
                ),
                // Syn represents a delimiter-braced tail macro as a statement.
                Stmt::Macro(call) if call.semi_token.is_none() => {
                    self.scoped(guarded(&call.attrs), |s| s.at_macro(&call.mac, tail));
                }
                _ => {
                    let previous = std::mem::replace(&mut self.position, Position::Other);
                    self.visit_stmt(statement);
                    self.position = previous;
                }
            }
        }
    }

    fn decision_arm(&mut self, visit: impl FnOnce(&mut Self)) {
        let previous = std::mem::replace(&mut self.in_decision_arm, true);
        visit(self);
        self.in_decision_arm = previous;
    }

    fn function(&mut self, sig: &syn::Signature, block: &syn::Block, attrs: &[Attribute]) {
        let name = if let Some(owner) = &self.implementation {
            format!("{owner}::{}", sig.ident)
        } else {
            sig.ident.to_string()
        };
        let name = if self.inline_depth == 0 {
            name
        } else {
            let mut inline: Vec<_> = self.module.rsplit("::").take(self.inline_depth).collect();
            inline.reverse();
            format!("{}::{name}", inline.join("::"))
        };
        let nested = !self.function.is_empty();
        let fixture = sig.ident.to_string().starts_with("fixture_");
        let previous = std::mem::replace(&mut self.function, name);
        let parameters = sig.inputs.iter().filter_map(|argument| match argument {
            syn::FnArg::Typed(argument) => match argument.pat.as_ref() {
                Pat::Ident(name) => Some(name.ident.clone()),
                _ => None,
            },
            syn::FnArg::Receiver(_) => None,
        }).collect();
        let previous_parameters = std::mem::replace(&mut self.parameters, parameters);
        let previous_arm = std::mem::replace(&mut self.in_decision_arm, false);
        let previous_guard = std::mem::replace(&mut self.guard_seen, false);
        self.scoped(guarded(attrs) || nested || fixture, |s| {
            for attr in attrs {
                s.visit_attribute(attr);
            }
            s.visit_signature(sig);
            s.block(block, Position::Return);
        });
        self.function = previous;
        self.parameters = previous_parameters;
        self.in_decision_arm = previous_arm;
        self.guard_seen = previous_guard;
    }

    fn is_pass_through(&self, result: &Expr) -> bool {
        match result {
            Expr::Lit(_) => true,
            Expr::Path(value) => value.path.is_ident("None")
                || value.path.get_ident().is_some_and(|name| self.parameters.contains(name)),
            Expr::Tuple(value) => value.elems.is_empty(),
            Expr::Paren(value) => self.is_pass_through(&value.expr),
            Expr::Group(value) => self.is_pass_through(&value.expr),
            _ => false,
        }
    }

    fn at_macro(&mut self, call: &Macro, position: Position) {
        let name = call
            .path
            .segments
            .last()
            .expect("macro has a path")
            .ident
            .to_string();
        if matches!(name.as_str(), "decide" | "consume_decision") {
            if self.blocked || self.function.is_empty() {
                self.error(
                    call.span(),
                    "seal marker outside a production decision function",
                );
                return;
            }
            // A production arm can return its decisive value or bind that
            // value for the native consumer in the same control flow.
            let producer = name == "decide";
            let deciding_position = position == Position::Return
                || (position == Position::Bind && self.in_decision_arm);
            if (producer && !deciding_position) || (!producer && position == Position::Other)
            {
                self.error(
                    call.span(),
                    "seal marker must return the adopted native value",
                );
                return;
            }
            let expected_path = if self.module.starts_with("rdna") {
                "crate"
            } else {
                "rdna"
            };
            let segments: Vec<_> = call
                .path
                .segments
                .iter()
                .map(|s| s.ident.to_string())
                .collect();
            if segments != [expected_path, name.as_str()] {
                self.error(
                    call.span(),
                    "seal macro must use its canonical crate-qualified name",
                );
                return;
            }
            let arguments = match syn::parse2::<Arguments>(call.tokens.clone()) {
                Ok(arguments) => arguments,
                Err(error) => {
                    self.error(
                        call.span(),
                        format!("seal marker needs a literal id and native expression: {error}"),
                    );
                    return;
                }
            };
            if producer && !self.in_decision_arm && !self.guard_seen
                && self.is_pass_through(&arguments.result)
            {
                self.error(call.span(), "pass-through stamp has no deciding branch");
                return;
            }
            self.visit_type(&arguments.policy);
            self.expression(&arguments.handle, Position::Other);
            // A second registered site must have its own deciding arm or return.
            self.scoped(true, |s| s.expression(&arguments.result, Position::Other));
            let start = call.path.span().start();
            let location = Location {
                file: self.file.clone(),
                module: self.module.clone(),
                function: self.function.clone(),
                span: (start.line, start.column + 1),
            };
            let id = arguments.id.value();
            let duplicate = self.message(call.span(), format!("duplicate seal site {id}"));
            self.effects.push(Effect::Site { branch: name == "decide", id, location, duplicate });
        } else if name == "include" {
            if self.file == "crates/rdna/src/seal.rs"
                && self.module == "rdna::seal"
                && self.function.is_empty()
                && known_generated_include(call, "/seal_keys.rs")
            {
                return;
            }
            let Ok(path) = syn::parse2::<LitStr>(call.tokens.clone()) else {
                self.error(
                    call.span(),
                    "generated include needs an accounted production source",
                );
                return;
            };
            let parent = Path::new(&self.file).parent().expect("source in workspace");
            let target = parent.join(path.value());
            let clean = clean_relative(&target);
            if !clean.starts_with("crates/") {
                self.error(call.span(), "seal include escapes source tree");
                return;
            }
            self.effects.push(Effect::Read {
                file: clean,
                module: self.module.clone(),
                dir: self.module_dir.clone(),
                blocked: self.blocked,
            });
        } else {
            if call
                .path
                .segments
                .iter()
                .any(|part| bridge(&part.ident.to_string()))
                || contains_marker_call(call.tokens.clone())
            {
                self.error(
                    call.span(),
                    "seal marker or bridge in an unchecked macro expansion",
                );
            }
            visit::visit_path(self, &call.path);
        }
    }

    fn module(&mut self, item: &syn::ItemMod) {
        let name = item.ident.to_string();
        let module = format!("{}::{name}", self.module);
        let source_dir = Path::new(&self.file)
            .parent()
            .expect("source in workspace")
            .to_path_buf();
        let blocked = self.blocked || guarded(&item.attrs) || prohibited_file(&name);
        if name == "__seal_sites" {
            let root = ROOTS
                .iter()
                .any(|(krate, file)| self.module == *krate && self.file == *file);
            let known = item.content.as_ref().is_some_and(|(_, items)| {
                items.len() == 1
                    && matches!(&items[0], Item::Macro(mac)
                    if mac.mac.path.is_ident("include") &&
                       known_generated_include(&mac.mac, "/seal_adapters.rs"))
            });
            if !root || !known || blocked || !item.attrs.is_empty() {
                self.error(item.span(), "unaccounted generated seal adapter module");
            }
            return;
        }
        let mut explicit = None;
        for attr in &item.attrs {
            if attr.path().is_ident("path") {
                if let Meta::NameValue(value) = &attr.meta {
                    if let Expr::Lit(literal) = &value.value {
                        if let Lit::Str(path) = &literal.lit {
                            explicit = Some(path.value());
                            continue;
                        }
                    }
                }
                self.error(attr.span(), "unaccounted module path");
            }
            if let Meta::List(list) = &attr.meta {
                if attr.path().is_ident("cfg_attr")
                    && contains_name(list.tokens.clone(), |name| name == "path")
                {
                    self.error(
                        attr.span(),
                        "conditional module path needs an accounted module",
                    );
                }
            }
        }
        if let Some((_, items)) = &item.content {
            let dir = self.module_dir.join(explicit.as_deref().unwrap_or(&name));
            let previous_module = std::mem::replace(&mut self.module, module);
            let previous_dir = std::mem::replace(&mut self.module_dir, dir);
            self.inline_depth += 1;
            self.scoped(blocked || !self.function.is_empty(), |s| {
                for item in items {
                    s.visit_item(item);
                }
            });
            self.inline_depth -= 1;
            self.module = previous_module;
            self.module_dir = previous_dir;
            return;
        }

        let mut flat: Option<PathBuf> = None;
        let (file, dir) = if let Some(path) = explicit {
            let dir = if self.inline_depth == 0 {
                &source_dir
            } else {
                &self.module_dir
            };
            let file = dir.join(path);
            let dir = file.parent().expect("module parent").to_path_buf();
            (file, dir)
        } else {
            let dir = self.module_dir.join(&name);
            flat = Some(dir.with_extension("rs"));
            let nested = dir.join("mod.rs");
            (nested, dir)
        };
        let escape = self.message(item.span(), "seal module path escapes source tree");
        self.effects.push(Effect::Module {
            flat,
            file,
            module,
            dir,
            blocked: blocked || !self.function.is_empty(),
            escape,
        });
    }
}

fn aliases_seal_macro(tree: &syn::UseTree, canonical_parent: bool) -> bool {
    fn is_macro(name: &syn::Ident) -> bool {
        matches!(name.to_string().as_str(), "decide" | "consume_decision")
    }
    match tree {
        syn::UseTree::Path(path) => {
            let parent = matches!(
                path.ident.to_string().as_str(),
                "crate" | "rdna" | "self" | "super"
            );
            aliases_seal_macro(&path.tree, canonical_parent && parent)
        }
        syn::UseTree::Name(name) => canonical_parent && is_macro(&name.ident),
        syn::UseTree::Rename(rename) => {
            (canonical_parent && is_macro(&rename.ident)) || is_macro(&rename.rename)
        }
        syn::UseTree::Group(group) => group
            .items
            .iter()
            .any(|item| aliases_seal_macro(item, canonical_parent)),
        syn::UseTree::Glob(_) => false,
    }
}

fn known_generated_include(include: &Macro, filename: &str) -> bool {
    let Ok(Expr::Macro(concat)) = syn::parse2::<Expr>(include.tokens.clone()) else {
        return false;
    };
    if !concat.mac.path.is_ident("concat") {
        return false;
    }
    let Ok(parts) = syn::parse::Parser::parse2(
        syn::punctuated::Punctuated::<Expr, Token![,]>::parse_terminated,
        concat.mac.tokens,
    ) else {
        return false;
    };
    let mut parts = parts.into_iter();
    let (Some(Expr::Macro(env)), Some(Expr::Lit(file)), None) =
        (parts.next(), parts.next(), parts.next())
    else {
        return false;
    };
    env.mac.path.is_ident("env")
        && syn::parse2::<LitStr>(env.mac.tokens).is_ok_and(|name| name.value() == "OUT_DIR")
        && matches!(file.lit, Lit::Str(name) if name.value() == filename)
}

fn expression_attributes(expression: &Expr) -> &[Attribute] {
    macro_rules! attributes {
        ($($variant:ident),* $(,)?) => {
            match expression {
                $(Expr::$variant(value) => &value.attrs,)*
                _ => &[],
            }
        };
    }
    attributes!(
        Array, Assign, Async, Await, Binary, Block, Break, Call, Cast, Closure, Const, Continue,
        Field, ForLoop, Group, If, Index, Infer, Let, Lit, Loop, Macro, Match, MethodCall, Paren,
        Path, Range, RawAddr, Reference, Repeat, Return, Struct, Try, TryBlock, Tuple, Unary,
        Unsafe, While, Yield,
    )
}

impl<'ast> Visit<'ast> for Scanner<'_> {
    fn visit_item(&mut self, item: &'ast Item) {
        match item {
            Item::Mod(item) => self.module(item),
            Item::Fn(item) => self.function(&item.sig, &item.block, &item.attrs),
            Item::Impl(item) => {
                let owner = item
                    .self_ty
                    .to_token_stream()
                    .to_string()
                    .replace(" :: ", "::");
                let owner = if let Some((_, implemented, _)) = &item.trait_ {
                    if owner == "DecisiveWitness" {
                        self.error(
                            item.span(),
                            "alternative decisive witness trait implementation",
                        );
                    }
                    format!(
                        "<{owner} as {}>",
                        implemented
                            .to_token_stream()
                            .to_string()
                            .replace(" :: ", "::")
                    )
                } else {
                    owner
                };
                let previous = self.implementation.replace(owner);
                self.scoped(guarded(&item.attrs), |s| visit::visit_item_impl(s, item));
                self.implementation = previous;
            }
            Item::Macro(item) => {
                let canonical = self.file == "crates/rdna/src/seal.rs"
                    && self.module == "rdna::seal"
                    && self.function.is_empty()
                    && item.mac.path.is_ident("macro_rules")
                    && item.ident.as_ref().is_some_and(|name| {
                        matches!(name.to_string().as_str(), "decide" | "consume_decision")
                    });
                if canonical {
                    return;
                }
                if item
                    .ident
                    .as_ref()
                    .is_some_and(|name| marker(&name.to_string()))
                {
                    self.error(item.span(), "alternate seal macro definition");
                }
                self.scoped(guarded(&item.attrs), |s| s.at_macro(&item.mac, Position::Other));
            }
            Item::Struct(item) if item.ident == "DecisiveWitness" => {
                if self.file != "crates/rdna/src/seal.rs"
                    || self.module != "rdna::seal"
                    || !matches!(item.vis, syn::Visibility::Public(_))
                    || item
                        .fields
                        .iter()
                        .any(|field| !matches!(field.vis, syn::Visibility::Inherited))
                    || item.attrs.iter().any(|attr| {
                        contains_name(attr.to_token_stream(), |name| {
                            matches!(name, "Clone" | "Copy" | "Default" | "Deserialize")
                        })
                    })
                {
                    self.error(
                        item.span(),
                        "non-opaque or non-canonical decisive witness definition",
                    );
                }
                visit::visit_item_struct(self, item);
            }
            Item::Type(item)
                if self.file == "crates/rdna/src/seal.rs"
                    && contains_name(item.ty.to_token_stream(), |name| {
                        name == "DecisiveWitness"
                    }) =>
            {
                self.error(item.span(), "alternative witness constructor type");
            }
            _ => visit::visit_item(self, item),
        }
    }

    fn visit_impl_item_fn(&mut self, item: &'ast syn::ImplItemFn) {
        self.function(&item.sig, &item.block, &item.attrs);
    }

    fn visit_trait_item_fn(&mut self, item: &'ast syn::TraitItemFn) {
        self.scoped(true, |s| visit::visit_trait_item_fn(s, item));
    }

    fn visit_local(&mut self, local: &'ast syn::Local) {
        self.scoped(guarded(&local.attrs), |s| {
            for attr in &local.attrs {
                s.visit_attribute(attr);
            }
            s.visit_pat(&local.pat);
            if let Some(init) = &local.init {
                let position = if matches!(local.pat, Pat::Wild(_)) {
                    Position::Other
                } else {
                    Position::Bind
                };
                s.expression(&init.expr, position);
                if let Some((_, alternative)) = &init.diverge {
                    s.guard_seen = true;
                    s.decision_arm(|s| s.expression(alternative, Position::Other));
                }
            }
        });
    }

    fn visit_block(&mut self, block: &'ast syn::Block) {
        self.block(block, Position::Other);
    }

    fn visit_expr(&mut self, expression: &'ast Expr) {
        let position = std::mem::replace(&mut self.position, Position::Other);
        self.scoped(
            guarded(expression_attributes(expression)),
            |s| match expression {
                Expr::Macro(call) => s.at_macro(&call.mac, position),
                Expr::Block(body) => s.block(&body.block, position),
                Expr::Unsafe(body) => s.block(&body.block, position),
                Expr::Return(exit) => {
                    if let Some(value) = &exit.expr {
                        s.expression(value, Position::Return);
                    }
                }
                Expr::If(arm) => {
                    s.expression(&arm.cond, Position::Adopt);
                    s.guard_seen = true;
                    s.decision_arm(|s| s.block(&arm.then_branch, position));
                    if let Some((_, alternative)) = &arm.else_branch {
                        s.decision_arm(|s| s.expression(alternative, position));
                    }
                }
                Expr::Match(branches) => {
                    s.expression(&branches.expr, Position::Adopt);
                    let has_alternatives = branches.arms.len() > 1;
                    s.guard_seen |= has_alternatives;
                    for arm in &branches.arms {
                        s.scoped(guarded(&arm.attrs), |s| {
                            s.visit_pat(&arm.pat);
                            if let Some((_, guard)) = &arm.guard {
                                s.expression(guard, Position::Adopt);
                            }
                            if has_alternatives {
                                s.decision_arm(|s| s.expression(&arm.body, position));
                            } else {
                                s.expression(&arm.body, position);
                            }
                        });
                    }
                }
                Expr::Try(value) => {
                    s.expression(&value.expr, Position::Other);
                    s.guard_seen = true;
                }
                Expr::Paren(value) => s.expression(&value.expr, position),
                Expr::Let(value) => {
                    s.visit_pat(&value.pat);
                    s.expression(&value.expr, position.operand());
                }
                Expr::Assign(store) => {
                    s.expression(&store.left, Position::Other);
                    s.expression(&store.right, Position::Adopt);
                }
                Expr::Binary(operation) => {
                    let operand = match operation.op {
                        BinOp::AddAssign(_) | BinOp::SubAssign(_) | BinOp::MulAssign(_)
                        | BinOp::DivAssign(_) | BinOp::RemAssign(_) | BinOp::BitXorAssign(_)
                        | BinOp::BitAndAssign(_) | BinOp::BitOrAssign(_) | BinOp::ShlAssign(_)
                        | BinOp::ShrAssign(_) => Position::Adopt,
                        _ => position.operand(),
                    };
                    s.expression(&operation.left, operand);
                    s.expression(&operation.right, operand);
                }
                Expr::Unary(operation) => s.expression(&operation.expr, position.operand()),
                Expr::Field(field) => s.expression(&field.base, position.operand()),
                Expr::MethodCall(call) => {
                    if bridge(&call.method.to_string()) {
                        s.error(call.method.span(), "direct seal adapter access");
                    }
                    s.expression(&call.receiver, Position::Adopt);
                    if let Some(turbofish) = &call.turbofish {
                        s.visit_angle_bracketed_generic_arguments(turbofish);
                    }
                    for argument in &call.args {
                        s.expression(argument, Position::Adopt);
                    }
                }
                Expr::Call(call) => {
                    s.expression(&call.func, Position::Other);
                    for argument in &call.args {
                        s.expression(argument, Position::Adopt);
                    }
                }
                Expr::Closure(_) | Expr::Async(_) | Expr::Const(_) => {
                    s.scoped(true, |s| visit::visit_expr(s, expression))
                }
                Expr::Struct(value)
                    if value
                        .path
                        .segments
                        .last()
                        .is_some_and(|part| part.ident == "DecisiveWitness") =>
                {
                    if s.file != "crates/rdna/src/seal.rs"
                        || s.module != "rdna::seal"
                        || s.function != "DecisiveWitness::new"
                        || s.blocked
                    {
                        s.error(value.span(), "alternative decisive witness constructor");
                    }
                    visit::visit_expr_struct(s, value);
                }
                Expr::Verbatim(tokens) if contains_marker_call(tokens.clone()) => {
                    s.error(expression.span(), "seal marker in unparsed expression")
                }
                _ => visit::visit_expr(s, expression),
            },
        );
        self.position = position;
    }

    fn visit_macro(&mut self, call: &'ast Macro) {
        self.at_macro(call, Position::Other);
    }

    fn visit_path_segment(&mut self, segment: &'ast syn::PathSegment) {
        let authorized_readback = segment.ident == "stage_table_probe_readback"
            && self.file == "crates/runtime/src/gpu/native_frame/issue/mod.rs"
            && self.function == "adopt_table_probe"
            && !self.blocked;
        if bridge(&segment.ident.to_string()) && !authorized_readback {
            self.error(segment.span(), "direct seal adapter access");
        }
        visit::visit_path_segment(self, segment);
    }

    fn visit_use_tree(&mut self, tree: &'ast syn::UseTree) {
        let spelling = tree.to_token_stream();
        if contains_name(spelling.clone(), bridge) || aliases_seal_macro(tree, true) {
            self.error(
                tree.span(),
                "seal macro aliases and adapter imports/re-exports are forbidden",
            );
        }
    }

    fn visit_attribute(&mut self, attr: &'ast Attribute) {
        if contains_name(attr.to_token_stream(), marker) {
            self.error(attr.span(), "seal marker or bridge in attribute");
        }
    }
}

use quote::ToTokens;

fn check_bindings<'a>(
    index: &Index,
    bindings: impl Iterator<Item = BranchBinding<'a>>,
) -> Result<
    (
        BTreeMap<&'a str, BranchBinding<'a>>,
        BTreeMap<&'a str, SiteOwner<'a>>,
    ),
    String,
> {
    let mut errors = Vec::new();
    let mut branches = BTreeMap::new();
    let mut consumers = BTreeMap::new();
    for binding in bindings {
        if let Some(prior) = branches.insert(binding.branch, binding) {
            if prior != binding {
                errors.push(format!("{}: conflicting branch bindings", binding.branch));
            }
        }
        if let Some(prior) = consumers.insert(binding.consumption, binding.consumer) {
            if prior != binding.consumer {
                errors.push(format!(
                    "{}: conflicting consumption owners",
                    binding.consumption
                ));
            }
        }
    }
    for (id, binding) in &branches {
        if syn::parse_str::<Type>(binding.result_type).is_err()
            || syn::parse::Parser::parse_str(syn::Pat::parse_single, binding.result_pattern)
                .is_err()
        {
            errors.push(format!("{id}: invalid typed result projection"));
        }
    }
    for (role, known, registered) in [
        (
            "branch",
            &index.branches,
            branches
                .iter()
                .map(|(&id, row)| (id, row.production))
                .collect::<BTreeMap<_, _>>(),
        ),
        ("consumption", &index.consumers, consumers.clone()),
    ] {
        for (&id, owner) in &registered {
            match known.get(id) {
                Some(site) if site.is_owner(*owner) => {}
                Some(site) => errors.push(format!(
                    "{id}: wrong {role} owner {}::{}, expected {}::{}",
                    site.file, site.function, owner.file, owner.function,
                )),
                None => errors.push(format!("{id}: registered {role} is missing from source")),
            }
        }
        for (id, location) in known {
            if !registered.contains_key(id.as_str()) {
                errors.push(format!(
                    "{}:{}: unregistered {role} {id}",
                    location.file, location.span.0
                ));
            }
        }
    }
    if errors.is_empty() {
        Ok((branches, consumers))
    } else {
        Err(errors.join("\n"))
    }
}

fn validate(workspace: &Path, cache: Option<Cache>) -> Result<Index, String> {
    let mut validator = Validator::new(workspace);
    validator.cache = cache;
    for (krate, file) in ROOTS {
        let file = Path::new(file);
        validator.read_module(file, (*krate).into(), file.parent().unwrap().into(), false);
    }
    // Unreachable, alternate crate roots, and test sources must not contain markers
    // that can appear with a different module graph/cargo target.
    for krate in ["rdna", "runtime"] {
        for dir in ["src", "tests", "examples", "benches"] {
            let dir = PathBuf::from(format!("crates/{krate}/{dir}"));
            scan_remaining(&mut validator, &dir)?;
        }
    }
    if validator.errors.is_empty() {
        Ok(validator.sites)
    } else {
        Err(validator.errors.join("\n"))
    }
}

fn scan_remaining(validator: &mut Validator<'_>, relative: &Path) -> Result<(), String> {
    let entries = match std::fs::read_dir(validator.workspace.join(relative)) {
        Ok(entries) => entries,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(()),
        Err(error) => return Err(format!("{}: {error}", relative.display())),
    };
    for entry in entries {
        let entry = entry.map_err(|error| error.to_string())?;
        let path = relative.join(entry.file_name());
        if entry.path().is_dir() {
            scan_remaining(validator, &path)?;
        } else if path.extension().is_some_and(|extension| extension == "rs")
            && !validator.visited_files.contains(&clean_relative(&path))
        {
            let source =
                std::fs::read_to_string(entry.path()).map_err(|error| error.to_string())?;
            if source.contains("decide")
                || source.contains("consume_decision")
                || source.contains("__seal_")
            {
                validator.read_source(
                    clean_relative(&path),
                    "<unaccounted>".into(),
                    relative.into(),
                    true,
                    &source,
                );
            }
        }
    }
    Ok(())
}

fn projection(outcome: ExpectedOutcome<'_>) -> String {
    match outcome {
        ExpectedOutcome::Pass => "Outcome::Pass".into(),
        ExpectedOutcome::Fail => "Outcome::Fail".into(),
        ExpectedOutcome::Route(route) => format!("Outcome::Route({route:?})"),
    }
}

fn generate(
    package: &str,
    index: &Index,
    branches: &BTreeMap<&str, BranchBinding<'_>>,
    consumers: &BTreeMap<&str, SiteOwner<'_>>,
) -> (String, String) {
    let mut keys = String::from("static CONSUMPTIONS: &[Site] = &[\n");
    let mut commit = String::from("#[allow(unused_macros)]\nmacro_rules! __seal_consume {\n");
    let consumption_keys: BTreeMap<_, _> = consumers
        .keys()
        .enumerate()
        .map(|(i, &id)| (id, i))
        .collect();
    for (&id, &number) in &consumption_keys {
        let location = &index.consumers[id];
        writeln!(keys, "    {},", location.code(id)).unwrap();
        if location.module.split("::").next() == Some(package) {
            adapter(&mut commit, package, id, number, None);
        }
    }
    keys.push_str("];\nstatic BRANCHES: &[Branch] = &[\n");
    let mut stage = String::from("#[allow(unused_macros)]\nmacro_rules! __seal_return {\n");
    for (number, (&id, binding)) in branches.iter().enumerate() {
        let location = &index.branches[id];
        let site = location.code(id);
        let predicate = binding.predicate;
        let outcome = projection(binding.outcome);
        let consumption = consumption_keys[binding.consumption];
        writeln!(keys, "    Branch {{ site: {site}, predicate: {predicate:?}, consumption: {consumption}, outcome: {outcome} }},").unwrap();
        if location.module.split("::").next() == Some(package) {
            adapter(&mut stage, package, id, number, Some(binding));
        }
    }
    keys.push_str("];\n");
    stage.push_str("    ($($tokens:tt)*) => { compile_error!(\"unregistered seal branch\") };\n}\n#[allow(unused_imports)]\npub(crate) use __seal_return;\n");
    commit.push_str("    ($($tokens:tt)*) => { compile_error!(\"unregistered seal consumer\") };\n}\n#[allow(unused_imports)]\npub(crate) use __seal_consume;\n");
    stage.push_str(&commit);
    (keys, stage)
}

fn adapter(
    code: &mut String,
    package: &str,
    id: &str,
    number: usize,
    branch: Option<&BranchBinding<'_>>,
) {
    let seal = if package == "rdna" {
        "crate::seal"
    } else {
        "::rdna::seal"
    };
    writeln!(
        code,
        "    ($policy:ty, $handle:expr, {id:?}, $native:expr) => {{{{"
    )
    .unwrap();
    if let Some(binding) = branch {
        writeln!(
            code,
            "        let native: {} = $native;",
            binding.result_type
        )
        .unwrap();
    } else {
        code.push_str("        let native = $native;\n");
    }
    code.push_str("        #[cfg(not(seal_erasure_reference))]\n");
    writeln!(
        code,
        "        if const {{ <$policy as {seal}::EvaluationPolicy>::SEALED_EVALUATION }} {{"
    )
    .unwrap();
    if let Some(binding) = branch {
        writeln!(code, "            #[allow(unreachable_patterns)]\n            match &native {{ {} => (), _ => panic!(\"wrong native outcome at {{}}\", {id:?}) }};", binding.result_pattern).unwrap();
    }
    let method = if branch.is_some() {
        "__seal_stage"
    } else {
        "__seal_commit"
    };
    writeln!(code, "            {seal}::{method}::<$policy>($handle, {number}, (module_path!(), file!(), line!(), column!()));").unwrap();
    code.push_str("        }\n        native\n    }};\n");
}

fn inputs(workspace: &Path) -> Result<Vec<(&'static str, String)>, String> {
    FAMILIES
        .iter()
        .map(|&family| {
            let path = workspace.join(CATALOGUE).join(format!("{family}.seal.tsv"));
            let source = std::fs::read_to_string(&path)
                .map_err(|error| format!("{}: {error}", path.display()))?;
            Ok((family, source))
        })
        .collect()
}

pub fn run(workspace: &Path, package: &str) {
    println!("cargo:rustc-check-cfg=cfg(seal_erasure_reference)");
    for path in [
        "crates/runtime/src",
        "crates/rdna/src",
        "crates/runtime/tests",
        "crates/rdna/tests",
        "crates/rdna/build_support",
        "crates/runtime/examples",
        "crates/rdna/examples",
        "crates/runtime/benches",
        "crates/rdna/benches",
    ] {
        let absolute = workspace.join(path);
        if absolute.exists() {
            println!("cargo:rerun-if-changed={}", absolute.display());
        }
    }
    let out = PathBuf::from(std::env::var_os("OUT_DIR").expect("cargo build-script output"));
    let (keys, adapters) = checked_with(workspace, package, Cache::open(&out))
        .unwrap_or_else(|error| panic!("seal registry:\n{error}"));
    for (file, content) in [("seal_keys.rs", keys), ("seal_adapters.rs", adapters)] {
        let path = out.join(file);
        if std::fs::read_to_string(&path).ok().as_deref() != Some(&content) {
            std::fs::write(path, content).expect("write checked seal bindings");
        }
    }
}

fn checked(workspace: &Path, package: &str) -> Result<(String, String), String> {
    checked_with(workspace, package, None)
}

fn checked_with(
    workspace: &Path,
    package: &str,
    cache: Option<Cache>,
) -> Result<(String, String), String> {
    let inputs = inputs(workspace)?;
    let mut entries = Vec::new();
    for (family, source) in &inputs {
        entries.extend(registry::parse(family, source)?);
    }
    let index = validate(workspace, cache)?;
    let (branches, consumers) = check_bindings(&index, entries.iter().map(|entry| entry.binding))?;
    Ok(generate(package, &index, &branches, &consumers))
}

#[cfg(test)]
mod tests {
    use super::*;

    const PATH: &str = "crates/rdna/src/native.rs";
    const STAMP: &str = r#"
        struct Native;
        impl Native {
            fn check<P>(handle: &mut P) -> bool {
                crate::decide!(P, handle, "checked", true)
            }
            fn consume<P>(handle: &mut P, value: bool) -> bool {
                crate::consume_decision!(P, handle, "native.consume", value)
            }
        }
    "#;

    fn good() -> String {
        STAMP.replace(
            "handle: &mut P) -> bool {",
            "handle: &mut P, enabled: bool) -> bool { if !enabled { return false; }",
        )
    }

    fn binding() -> BranchBinding<'static> {
        BranchBinding {
            predicate: "native.check",
            branch: "checked",
            outcome: ExpectedOutcome::Pass,
            production: SiteOwner {
                file: PATH,
                function: "Native::check",
            },
            consumption: "native.consume",
            consumer: SiteOwner {
                file: PATH,
                function: "Native::consume",
            },
            result_type: "bool",
            result_pattern: "true",
        }
    }

    fn fixture(path: &str, source: &str, binding: BranchBinding<'_>) -> Result<(), String> {
        let mut validator = Validator::new(Path::new("."));
        validator.read_source(
            path.into(),
            "rdna::native".into(),
            PathBuf::new(),
            false,
            source,
        );
        if !validator.errors.is_empty() {
            return Err(validator.errors.join("\n"));
        }
        check_bindings(&validator.sites, std::iter::once(binding)).map(|_| ())
    }

    fn rejected(path: &str, source: &str, binding: BranchBinding<'_>, error: &str) {
        let found = fixture(path, source, binding).expect_err("bad seal source was accepted");
        assert!(found.contains(error), "{found}");
    }

    #[test]
    fn accepts_exact_registered_production_pair() {
        fixture(PATH, &good(), binding()).unwrap();
    }

    #[test]
    fn rejects_pass_through_stamp_before_it_can_earn_a_witness() {
        let error = "pass-through stamp has no deciding branch";
        rejected(PATH, STAMP, binding(), error);
        let parameter = STAMP
            .replace("handle: &mut P) -> bool", "handle: &mut P, value: bool) -> bool")
            .replace(r#""checked", true"#, r#""checked", value"#);
        rejected(PATH, &parameter, binding(), error);
    }

    #[test]
    fn accepts_a_native_arm_binding_and_rejects_an_unconditional_binding() {
        let bind = STAMP
            .replace("crate::decide!", "let result = crate::decide!")
            .replace(r#""checked", true)"#, r#""checked", true); result"#);
        rejected(PATH, &bind, binding(), "must return the adopted native value");
        let guarded = bind
            .replace("handle: &mut P) -> bool {", "handle: &mut P, enabled: bool) -> bool {")
            .replace("let result =", "if enabled { let result =")
            .replace("); result", "); result } else { false }");
        fixture(PATH, &guarded, binding()).unwrap();
    }

    #[test]
    fn rejects_duplicate_and_missing_or_unknown_sites() {
        let good = good();
        rejected(
            PATH,
            &format!("{good}{good}"),
            binding(),
            "duplicate seal site checked",
        );
        rejected(
            PATH,
            &good.replace("\"checked\"", "\"other\""),
            binding(),
            "unregistered branch other",
        );
        rejected(
            PATH,
            &good.replace("crate::decide!(P, handle, \"checked\", true)", "true"),
            binding(),
            "registered branch is missing",
        );
    }

    #[test]
    fn rejects_wrong_owner_and_invalid_result_projection() {
        let mut wrong = binding();
        wrong.production.function = "Other::check";
        rejected(PATH, &good(), wrong, "wrong branch owner");
        let mut wrong = binding();
        wrong.result_pattern = "Ok(";
        rejected(PATH, &good(), wrong, "invalid typed result projection");
    }

    #[test]
    fn rejects_direct_adapter_alias_and_wrapping_macro() {
        let call = "fn forged() { rdna::seal::__seal_stage::<On>(); }";
        rejected(
            PATH,
            &format!("{}{call}", good()),
            binding(),
            "direct seal adapter access",
        );
        let alias = "pub use rdna::seal::__seal_stage as forged;";
        rejected(
            PATH,
            &format!("{}{alias}", good()),
            binding(),
            "adapter imports/re-exports are forbidden",
        );
        let wrapper = r#"macro_rules! forged { () => { crate::decide!(P, h, "checked", true) }; }"#;
        rejected(
            PATH,
            &format!("{}{wrapper}", good()),
            binding(),
            "unchecked macro expansion",
        );
    }

    #[test]
    fn rejects_diagnostic_test_fixture_and_unadopted_sites() {
        for path in [
            "crates/rdna/src/what_if.rs",
            "crates/rdna/src/what_if/probe.rs",
            "crates/rdna/src/witness_gpu.rs",
            "crates/rdna/src/survey.rs",
            "crates/rdna/src/tests/native.rs",
        ] {
            rejected(path, &good(), binding(), "outside a production decision");
        }
        let mixed = good().replace("struct Native;", "#[cfg(test)] mod mixed { struct Native;") + "}";
        rejected(PATH, &mixed, binding(), "outside a production decision");
        let nested = good().replace(
            "fn check<P>",
            "#[cfg(all(test, feature = \"a\"))] fn check<P>",
        );
        rejected(PATH, &nested, binding(), "outside a production decision");
        let nested = good().replace(
            "crate::decide!(P, handle, \"checked\", true)",
            "#[cfg(test)] loop { return crate::decide!(P, handle, \"checked\", true); }",
        );
        rejected(PATH, &nested, binding(), "outside a production decision");
        let closure = good()
            .replace("crate::decide!", "let probe = || crate::decide!")
            .replace("\"checked\", true)", "\"checked\", true); probe()");
        rejected(PATH, &closure, binding(), "outside a production decision");
        let discarded = good()
            .replace("crate::decide!", "let _ = crate::decide!")
            .replace("\"checked\", true)", "\"checked\", true); true");
        rejected(
            PATH,
            &discarded,
            binding(),
            "must return the adopted native value",
        );
    }

    #[test]
    fn rejects_a_discarded_consumer() {
        let call = r#"crate::consume_decision!(P, handle, "native.consume", value)"#;
        let discarded = good().replace(call, &format!("let _ = {call}; value"));
        rejected(
            PATH,
            &discarded,
            binding(),
            "must return the adopted native value",
        );
    }

    #[test]
    fn rejects_nonliteral_id_and_unaccounted_include() {
        rejected(
            PATH,
            &good().replace("\"checked\"", "dynamic"),
            binding(),
            "needs a literal id",
        );
        rejected(
            PATH,
            &format!("{} include!(env!(\"GENERATED\"));", good()),
            binding(),
            "generated include needs an accounted production source",
        );
    }

    #[test]
    fn cache_flags_accept_only_zero_and_one() {
        let mut reader = Reader(&[0, 1, 2]);
        assert_eq!(reader.flag(), Some(false));
        assert_eq!(reader.flag(), Some(true));
        assert_eq!(reader.flag(), None);
    }

    #[test]
    fn damaged_cache_entry_is_never_replayed() {
        let out = scratch("damage");
        Cache::open(&out).expect("cache opens");
        let read = || {
            let mut validator = Validator::new(Path::new("."));
            validator.cache = Some(Cache { dir: out.join("seal_scan") });
            validator.read_source(
                "crates/rdna/src/native.rs".into(),
                "rdna::native".into(),
                PathBuf::new(),
                false,
                "fn broken( {",
            );
            validator.errors
        };
        let expected = read();
        assert!(expected.iter().any(|error| error.contains("Rust syntax")), "{expected:?}");
        let entry = std::fs::read_dir(out.join("seal_scan"))
            .unwrap()
            .map(|entry| entry.unwrap().path())
            .find(|path| path.extension().is_some_and(|extension| extension == "bin"))
            .expect("entry stored");
        let stored = std::fs::read(&entry).unwrap();
        assert_eq!(read(), expected);
        for index in 0..stored.len() {
            let mut damaged = stored.clone();
            damaged[index] ^= 1;
            std::fs::write(&entry, &damaged).unwrap();
            assert_eq!(read(), expected, "byte {index}");
            assert_eq!(std::fs::read(&entry).unwrap(), stored, "byte {index} not rewritten");
        }
        for len in [0, stored.len() / 2, stored.len() - 1] {
            std::fs::write(&entry, &stored[..len]).unwrap();
            assert_eq!(read(), expected, "length {len}");
            assert_eq!(std::fs::read(&entry).unwrap(), stored, "length {len} not rewritten");
        }
        let _ = std::fs::remove_dir_all(&out);
    }

    fn scratch(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("seal-scan-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        dir
    }

    #[test]
    fn cached_scan_matches_a_fresh_scan_of_both_production_graphs() {
        let workspace = Path::new(env!("CARGO_MANIFEST_DIR"))
            .ancestors()
            .nth(2)
            .unwrap();
        let out = scratch("graphs");
        let fresh = checked(workspace, "rdna").unwrap();
        let cold = checked_with(workspace, "rdna", Some(Cache::open(&out).expect("cache opens"))).unwrap();
        let warm = checked_with(workspace, "rdna", Some(Cache::open(&out).expect("cache opens"))).unwrap();
        assert_eq!(cold, fresh);
        assert_eq!(warm, fresh);
        assert!(std::fs::read_dir(out.join("seal_scan")).unwrap().count() > 10);
        let _ = std::fs::remove_dir_all(&out);
    }

    #[test]
    fn cache_never_replays_a_different_source_under_the_same_key() {
        let out = scratch("source");
        let read = |source: &str| {
            let mut validator = Validator::new(Path::new("."));
            validator.cache = Some(Cache::open(&out).expect("cache opens"));
            validator.read_source(
                "crates/rdna/src/native.rs".into(),
                "rdna::native".into(),
                PathBuf::new(),
                false,
                source,
            );
            validator.errors
        };
        assert!(read("fn fine() {}").is_empty());
        assert!(read("fn fine() {}").is_empty());
        let broken = read("fn broken( {");
        assert!(broken.iter().any(|error| error.contains("Rust syntax")), "{broken:?}");
        assert_eq!(read("fn broken( {"), broken);
        assert!(read("fn fine() {}").is_empty());
        let _ = std::fs::remove_dir_all(&out);
    }

    #[test]
    fn checked_registry_agrees_with_both_production_graphs() {
        let workspace = Path::new(env!("CARGO_MANIFEST_DIR"))
            .ancestors()
            .nth(2)
            .unwrap();
        let (keys, adapters) = checked(workspace, "rdna").unwrap();
        assert!(keys.contains("example.checked.fail"));
        assert!(adapters.contains("Result<u32, TooLarge>"));
    }
}
