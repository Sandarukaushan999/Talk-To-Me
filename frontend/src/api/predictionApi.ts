import { apiClient } from './client';

export type PredictionResponse = {
  label: string;
  confidence: number;
};

export type PredictionRequest = {
  image_base64: string;
};

export async function predictGesture(imageBase64: string): Promise<PredictionResponse> {
  const response = await apiClient.post<PredictionResponse>(
    '/api/v1/predict',
    {
      image_base64: imageBase64,
    } as PredictionRequest
  );
  return response.data;
}

