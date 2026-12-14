use std::fs; // file-system functions (read_to_string, ...)
use std::path::Path; // a borrowed file path (the owned version is `PathBuf`)

use anyhow::{Context, Result, bail};

pub fn load_dataset(path: &Path) -> Result<Vec<String>> {
    let text = fs::read_to_string(path)
        .with_context(|| format!("could not read knowledge-base file `{}`", path.display()))?;
    let chunks: Vec<String> = text
        .lines()
        .map(str::trim)
        .filter(|line| !line.is_empty())
        .map(String::from)
        .collect();

    if chunks.is_empty() {
        bail!("knowledge base is empty: `{}`", path.display());
    }
    Ok(chunks)
}
