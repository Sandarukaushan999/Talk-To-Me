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

// Reset the backend sequence buffer when starting a new recognition session.
export async function resetPredictionBuffer(): Promise<void> {
  try {
    await apiClient.post('/api/v1/predict/reset');
  } catch (error) {
    // Silently ignore errors so the UI doesn't break if the reset fails.
    console.error('Failed to reset prediction buffer', error);
  }
}

