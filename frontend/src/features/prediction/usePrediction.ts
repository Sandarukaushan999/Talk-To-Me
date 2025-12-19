import { useState, useEffect, useRef, useCallback } from 'react';
import { predictGesture } from '../../api/predictionApi';
import type { PredictionResponse, HandLandmarks } from '../../api/predictionApi';

interface UsePredictionOptions {
  imageBase64: string | null;
  enabled?: boolean;
  debounceMs?: number;
  smoothingWindow?: number; // Number of recent predictions to consider for majority voting
  minConfidence?: number; // Minimum confidence to display
}

export function usePrediction(options: UsePredictionOptions) {
  const { 
    imageBase64, 
    enabled = true, 
    debounceMs = 300,  // Faster predictions
    smoothingWindow = 3,  // Smaller window for quicker response
    minConfidence = 0.4  // Lower threshold to catch more gestures
  } = options;
  
  const [label, setLabel] = useState<string>('');
  const [confidence, setConfidence] = useState<number>(0);
  const [isLoading, setIsLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [landmarks, setLandmarks] = useState<HandLandmarks | null>(null);
  const debounceTimerRef = useRef<number | null>(null);
  
  // Prediction history for smoothing/majority voting
  const predictionHistoryRef = useRef<Array<{ label: string; confidence: number }>>([]);

  // Helper to clear current prediction and history (used when moving to next gesture)
  const resetPrediction = useCallback(() => {
    setLabel('');
    setConfidence(0);
    setLandmarks(null);
    predictionHistoryRef.current = [];
  }, []);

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
        
        // Only process if we got a valid prediction
        if (result.label && result.confidence >= minConfidence) {
          // Update landmarks for visualization
          setLandmarks(result.landmarks ?? null);
          // Add to prediction history
          predictionHistoryRef.current.push({
            label: result.label,
            confidence: result.confidence
          });
          
          // Keep only recent predictions
          if (predictionHistoryRef.current.length > smoothingWindow) {
            predictionHistoryRef.current.shift();
          }
          
          // Majority voting: find the most common label in recent predictions
          const labelCounts: Record<string, { count: number; totalConfidence: number }> = {};
          predictionHistoryRef.current.forEach(pred => {
            if (!labelCounts[pred.label]) {
              labelCounts[pred.label] = { count: 0, totalConfidence: 0 };
            }
            labelCounts[pred.label].count++;
            labelCounts[pred.label].totalConfidence += pred.confidence;
          });
          
          // Find label with highest count (majority)
          let majorityLabel = '';
          let maxCount = 0;
          let avgConfidence = 0;
          
          for (const [label, stats] of Object.entries(labelCounts)) {
            if (stats.count > maxCount) {
              maxCount = stats.count;
              majorityLabel = label;
              avgConfidence = stats.totalConfidence / stats.count;
            }
          }
          
          // Only update if we have a clear majority (at least 60% of recent predictions)
          const majorityThreshold = Math.ceil(smoothingWindow * 0.6);
          if (maxCount >= majorityThreshold && majorityLabel) {
            setLabel(majorityLabel);
            setConfidence(avgConfidence);
          } else if (predictionHistoryRef.current.length < smoothingWindow) {
            // If we don't have enough history yet, use current prediction
            setLabel(result.label);
            setConfidence(result.confidence);
          }
          // Otherwise, keep previous prediction (don't update on uncertain predictions)
        } else {
          // Low-confidence / empty prediction:
          //
          // Previously we aggressively cleared the current label when a short run
          // of low-confidence frames appeared. In practice this meant that the
          // UI text often disappeared almost immediately after a gesture was
          // recognised, while text-to-speech was still playing – very confusing
          // for users.
          //
          // Instead we now keep showing the last confident label until either:
          //  - a new confident prediction replaces it, or
          //  - the caller explicitly resets via resetPrediction().
          //
          // So for low-confidence frames we simply don't update the label here.
        }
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
  }, [imageBase64, enabled, debounceMs, smoothingWindow, minConfidence]);

  return {
    label,
    confidence,
    isLoading,
    error,
    resetPrediction,
    landmarks,
  };
}

