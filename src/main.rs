mod dataset;
mod ollama;
mod similarity;

use std::env;
use std::path::Path;

use anyhow::Result;

use dataset::load_dataset;
use ollama::{DEFAULT_BASE_URL, OllamaClient};

const DEFAULT_KNOWLEDGE_BASE: &str = "cat-facts.txt";

fn main() -> Result<()> {
    let kb_file: String = env::args()
        .nth(1)
        .unwrap_or_else(|| DEFAULT_KNOWLEDGE_BASE.to_string());

    let dataset = load_dataset(Path::new(&kb_file))?;

    println!("Loaded {} chunks from {}", dataset.len(), kb_file);
    println!("First two chunks:");
    for chunk in dataset.iter().take(2) {
        println!("- {chunk}");
    }

    let client = OllamaClient::new(DEFAULT_BASE_URL);
    let embeddings = client.embed(&dataset)?;
    println!(
        "Embedded {} chunks, dimension {}",
        embeddings.len(),
        embeddings[0].len()
    );

    Ok(())
}
