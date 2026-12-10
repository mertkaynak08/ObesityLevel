export interface PredictRequest {
  Gender: 'Male' | 'Female';
  Age: number;
  Height: number;
  Weight: number;
  family_history_with_overweight: 'yes' | 'no';
  FAVC: 'yes' | 'no';
  FCVC: number;
  NCP: number;
  CAEC: 'no' | 'Sometimes' | 'Frequently' | 'Always';
  SMOKE: 'yes' | 'no';
  CH2O: number;
  SCC: 'yes' | 'no';
  FAF: number;
  TUE: number;
  CALC: 'no' | 'Sometimes' | 'Frequently' | 'Always';
  MTRANS: 'Automobile' | 'Bike' | 'Motorbike' | 'Public_Transportation' | 'Walking';
}

export interface PredictResponse {
  predicted_class: string;
  probabilities: Record<string, number>;
  model_name: string;
  model_test_f1: number;
  height?: number | null;
  weight?: number | null;
}

export interface ChatMessage {
  role: 'user' | 'assistant' | 'model' | 'system';
  content: string;
}

export interface ChatRequest {
  messages: ChatMessage[];
  prediction_context?: PredictResponse | null;
  is_first_message?: boolean;
}

export interface ChatResponse {
  reply: string;
  model_used: string;
  total_tokens?: number | null;
}

export interface UIMessage {
  id: string;
  role: 'user' | 'assistant';
  content: string;
  timestamp: Date;
}
