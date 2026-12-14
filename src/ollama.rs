use anyhow::{Context, Result, bail};
use reqwest::blocking::Client;
use serde::{Deserialize, Serialize};

pub const DEFAULT_BASE_URL: &str = "http://localhost:11434";
pub const EMBEDDING_MODEL: &str = "hf.co/CompendiumLabs/bge-base-en-v1.5-gguf";

#[derive(Serialize)]
struct EmbedRequest<'a> {
    model: &'a str,
    input: &'a [String],
}

#[derive(Deserialize)]
struct EmbedResponse {
    embeddings: Vec<Vec<f32>>,
}

pub struct OllamaClient {
    http: Client,
    base_url: String,
}

impl OllamaClient {
    /// `base_url` is e.g. `DEFAULT_BASE_URL`. Tests pass a fake URL.
    pub fn new(base_url: &str) -> Self {
        Self {
            http: Client::new(),
            base_url: base_url.to_string(),
        }
    }

    /// Embed all texts in ONE request to `POST {base_url}/api/embed`.
    /// Returns one vector per input text, in the same order.
    /// Empty input returns an empty Vec without contacting the server.
    pub fn embed(&self, texts: &[String]) -> Result<Vec<Vec<f32>>> {
        if texts.is_empty() {
            return Ok(Vec::new());
        }

        let request = EmbedRequest {
            model: EMBEDDING_MODEL,
            input: texts,
        };

        let url = format!("{}/api/embed", self.base_url);
        let body = self
            .http
            .post(&url)
            .json(&request)
            .send()
            .with_context(|| format!("could not reach Ollama at {url}. Is it running?"))?
            .error_for_status()
            .context("Ollama returned an error status")?
            .text()
            .context("could not read Ollama's response body")?;

        parse_embed_response(&body, texts.len())
    }
}

/// Parse the JSON body of an `/api/embed` response.
/// Errors if the JSON is invalid, has no `embeddings` field,
/// or contains a different number of vectors than `expected`.
pub fn parse_embed_response(body: &str, expected: usize) -> Result<Vec<Vec<f32>>> {
    let response: EmbedResponse =
        serde_json::from_str(body).context("Ollama's embed response is not the expected JSON")?;

    if response.embeddings.len() != expected {
        bail!(
            "expected {expected} embeddings but Ollama returned {}",
            response.embeddings.len()
        );
    }

    Ok(response.embeddings)
}
