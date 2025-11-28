import { useState, useEffect, useRef } from 'react';
import { predictGesture } from '../../api/predictionApi';
import type { PredictionResponse } from '../../api/predictionApi';

interface UsePredictionOptions {
  imageBase64: string | null;
  enabled?: boolean;
  debounceMs?: number;
}

export function usePrediction(options: UsePredictionOptions) {
  const { imageBase64, enabled = true, debounceMs = 1000 } = options;
  const [label, setLabel] = useState<string>('');
  const [confidence, setConfidence] = useState<number>(0);
  const [isLoading, setIsLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const debounceTimerRef = useRef<number | null>(null);

  useEffect(() => {
    if (!enabled || !imageBase64) {
      return;
    }

    // Clear previous timer
    if (debounceTimerRef.current !== null) {
      clearTimeout(debounceTimerRef.current);
    }

    // Set up debounced prediction
    debounceTimerRef.current = window.setTimeout(async () => {
      setIsLoading(true);
      setError(null);

      try {
        const result: PredictionResponse = await predictGesture(imageBase64);
        setLabel(result.label);
        setConfidence(result.confidence);
      } catch (err) {
        const errorMessage =
          err instanceof Error ? err.message : 'Prediction failed';
        setError(errorMessage);
        console.error('Prediction error:', err);
      } finally {
        setIsLoading(false);
      }
    }, debounceMs);

    return () => {
      if (debounceTimerRef.current !== null) {
        clearTimeout(debounceTimerRef.current);
      }
    };
  }, [imageBase64, enabled, debounceMs]);

  return {
    label,
    confidence,
    isLoading,
    error,
  };
}

