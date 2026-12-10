use std::{
    io::{self, Read},
    time::{SystemTime, UNIX_EPOCH},
};

use jsonwebtoken::{
    Algorithm, DecodingKey, EncodingKey, Header as JwtHeader, Validation, decode, encode,
};
use serde::{Deserialize, Serialize};
use tiny_http::{Header, Method, Request, Response, Server, StatusCode};

use crate::{chat::generate_response, llm::LLM};

const MAX_REQUEST_BODY_BYTES: usize = 1024 * 1024;
const API_KEY_TTL_SECONDS: u64 = 24 * 60 * 60;
const JWT_ISSUER: &str = "rustgpt-api";

#[derive(Deserialize)]
struct GenerateRequest {
    prompt: String,
}

#[derive(Serialize)]
struct GenerateResponse {
    response: String,
}

#[derive(Deserialize, Serialize)]
struct ApiClaims {
    iss: String,
    sub: String,
    iat: u64,
    exp: u64,
}

pub fn serve_api(llm: &mut LLM, chat_data: &[String], port: u16) -> io::Result<()> {
    let mut signing_secret = [0u8; 32];
    getrandom::fill(&mut signing_secret).map_err(io::Error::other)?;
    let api_key = create_api_key(&signing_secret)?;
    let server = Server::http(("127.0.0.1", port)).map_err(io::Error::other)?;

    println!("\n");
    println!("API listening on http://127.0.0.1:{port} (POST /generate)");
    println!("\n");
    println!("API key (JWT, expires in 24 hours): {api_key}");
    println!("\n");
    println!(
        "Send {{ \"prompt\": \"Your prompt here\" }} as JSON in the POST body to http://127.0.0.1:{port}/generate"
    );
    println!("Send the API key in the Authorization header as 'Bearer <API_KEY>'");
    println!("\n");

    for request in server.incoming_requests() {
        handle_request(request, llm, chat_data, &signing_secret)?;
    }

    Ok(())
}

fn create_api_key(secret: &[u8]) -> io::Result<String> {
    let issued_at = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_err(io::Error::other)?
        .as_secs();
    let claims = ApiClaims {
        iss: JWT_ISSUER.to_string(),
        sub: "api-key".to_string(),
        iat: issued_at,
        exp: issued_at + API_KEY_TTL_SECONDS,
    };

    let key = EncodingKey::from_secret(secret).map_err(io::Error::other)?;
    encode(&JwtHeader::new(Algorithm::HS256), &claims, &key).map_err(io::Error::other)
}

fn validate_api_key(auth_header: Option<&str>, secret: &[u8]) -> bool {
    let Some(token) = auth_header
        .and_then(|header| header.split_once(' '))
        .filter(|(scheme, token)| scheme.eq_ignore_ascii_case("Bearer") && !token.trim().is_empty())
        .map(|(_, token)| token.trim())
    else {
        return false;
    };

    let mut validation = Validation::new(Algorithm::HS256);
    validation.set_issuer(&[JWT_ISSUER]);
    validation.leeway = 0;
    let Ok(key) = DecodingKey::from_secret(secret) else {
        return false;
    };
    decode::<ApiClaims>(token, &key, &validation)
        .map(|data| data.claims.sub == "api-key" && data.claims.iat < data.claims.exp)
        .unwrap_or(false)
}

fn handle_request(
    mut request: Request,
    llm: &mut LLM,
    chat_data: &[String],
    secret: &[u8],
) -> io::Result<()> {
    let authorization = request
        .headers()
        .iter()
        .find(|header| header.field.equiv("Authorization"))
        .map(|header| header.value.as_str());
    if !validate_api_key(authorization, secret) {
        return respond_json(
            request,
            StatusCode(401),
            &serde_json::json!({ "error": "Valid Bearer API key required" }),
        );
    }

    if request.url() != "/generate" {
        return respond_json(
            request,
            StatusCode(404),
            &serde_json::json!({ "error": "Not found" }),
        );
    }
    if request.method() != &Method::Post {
        return respond_json(
            request,
            StatusCode(405),
            &serde_json::json!({ "error": "Use POST /generate" }),
        );
    }

    let mut body = Vec::new();
    request
        .as_reader()
        .take((MAX_REQUEST_BODY_BYTES + 1) as u64)
        .read_to_end(&mut body)?;
    if body.len() > MAX_REQUEST_BODY_BYTES {
        return respond_json(
            request,
            StatusCode(413),
            &serde_json::json!({ "error": "Request body exceeds 1 MiB" }),
        );
    }

    let input: GenerateRequest = match serde_json::from_slice(&body) {
        Ok(input) => input,
        Err(_) => {
            return respond_json(
                request,
                StatusCode(400),
                &serde_json::json!({ "error": "Expected JSON with a string prompt field" }),
            );
        }
    };
    let prompt = input.prompt.trim();
    if prompt.is_empty() {
        return respond_json(
            request,
            StatusCode(400),
            &serde_json::json!({ "error": "Prompt must not be empty" }),
        );
    }

    let response = generate_response(llm, chat_data, prompt);
    respond_json(request, StatusCode(200), &GenerateResponse { response })
}

fn respond_json<T: Serialize>(request: Request, status: StatusCode, body: &T) -> io::Result<()> {
    let body = serde_json::to_string(body).map_err(io::Error::other)?;
    let content_type = Header::from_bytes("Content-Type", "application/json")
        .map_err(|()| io::Error::other("invalid JSON content-type header"))?;
    request
        .respond(
            Response::from_string(body)
                .with_status_code(status)
                .with_header(content_type),
        )
        .map_err(io::Error::other)
}

#[cfg(test)]
mod tests {
    use std::{
        io::{Read, Write},
        net::TcpStream,
        time::Duration,
    };

    use super::*;

    #[test]
    fn generated_api_key_is_valid_and_signature_protected() {
        let secret = [42u8; 32];
        let token = create_api_key(&secret).unwrap();
        let authorization = format!("Bearer {token}");

        assert!(validate_api_key(Some(&authorization), &secret));
        assert!(!validate_api_key(Some(&authorization), &[24u8; 32]));

        let mut tampered_token = token.into_bytes();
        let final_byte = tampered_token.len() - 1;
        tampered_token[final_byte] = if tampered_token[final_byte] == b'a' {
            b'b'
        } else {
            b'a'
        };
        let tampered_authorization =
            format!("Bearer {}", String::from_utf8(tampered_token).unwrap());
        assert!(!validate_api_key(Some(&tampered_authorization), &secret));
    }

    #[test]
    fn api_key_requires_bearer_scheme() {
        let secret = [42u8; 32];
        let token = create_api_key(&secret).unwrap();

        assert!(!validate_api_key(Some(&token), &secret));
        assert!(!validate_api_key(Some("Basic dXNlcjpwYXNz"), &secret));
        assert!(!validate_api_key(None, &secret));
    }

    #[test]
    fn authenticated_generate_request_uses_saved_chat_examples() {
        let server = Server::http(("127.0.0.1", 0)).unwrap();
        let address = server.server_addr().to_ip().unwrap();
        let secret = [42u8; 32];
        let token = create_api_key(&secret).unwrap();
        let handle = std::thread::spawn(move || {
            let mut llm = LLM::default();
            let examples = vec!["User: hello Assistant: saved answer </s>".to_string()];
            handle_request(server.recv().unwrap(), &mut llm, &examples, &secret).unwrap();
        });

        let mut stream = TcpStream::connect(address).unwrap();
        stream
            .set_read_timeout(Some(Duration::from_secs(5)))
            .unwrap();
        let body = r#"{"prompt":"hello"}"#;
        write!(
            stream,
            "POST /generate HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer {token}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
            body.len()
        )
        .unwrap();
        let mut response = String::new();
        stream.read_to_string(&mut response).unwrap();
        handle.join().unwrap();

        let (headers, body) = response.split_once("\r\n\r\n").unwrap();
        assert!(headers.starts_with("HTTP/1.1 200"));
        let json: serde_json::Value = serde_json::from_str(body).unwrap();
        assert_eq!(json["response"], "saved answer");
    }
}
