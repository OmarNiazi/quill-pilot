import { requestUrl } from "obsidian";

export interface SuggestRequest {
  prefix: string;
  max_new_tokens: number;
  temperature: number;
  top_k: number;
  stop_at_eot?: boolean;
}

export interface SuggestResponse {
  suggestion: string;
  tokens_generated: number;
  ms: number;
  truncated_prefix: boolean;
}

export interface HealthResponse {
  status: string;
  params: number;
  trained_steps: number;
  device: string;
  max_seq_len: number;
}

export class QuillPilotClient {
  constructor(private baseUrl: string) {}

  setBaseUrl(url: string): void {
    this.baseUrl = url;
  }

  async health(): Promise<HealthResponse> {
    const res = await requestUrl({
      url: `${this.baseUrl}/health`,
      method: "GET",
      throw: false,
    });
    if (res.status !== 200) {
      throw new Error(`health ${res.status}: ${res.text}`);
    }
    return res.json as HealthResponse;
  }

  async suggest(req: SuggestRequest, signal?: AbortSignal): Promise<SuggestResponse> {
    // Obsidian's requestUrl doesn't accept AbortSignal directly; we check manually afterwards.
    const res = await requestUrl({
      url: `${this.baseUrl}/suggest`,
      method: "POST",
      contentType: "application/json",
      body: JSON.stringify(req),
      throw: false,
    });

    if (signal?.aborted) {
      throw new DOMException("aborted", "AbortError");
    }
    if (res.status !== 200) {
      throw new Error(`suggest ${res.status}: ${res.text}`);
    }
    return res.json as SuggestResponse;
  }
}
