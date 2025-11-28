import { useEffect, useRef, useState, useCallback } from 'react';

interface UseFrameCaptureOptions {
  interval?: number; // milliseconds between captures
  enabled?: boolean;
}

export function useFrameCapture(
  videoRef: React.RefObject<HTMLVideoElement>,
  options: UseFrameCaptureOptions = {}
) {
  const { interval = 1000, enabled = true } = options;
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const [latestFrame, setLatestFrame] = useState<string | null>(null);
  const intervalRef = useRef<number | null>(null);

  const captureFrame = useCallback(() => {
    if (!videoRef.current || !canvasRef.current) {
      return;
    }

    const video = videoRef.current;
    const canvas = canvasRef.current;

    // Set canvas dimensions to match video
    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;

    // Draw current video frame to canvas
    const ctx = canvas.getContext('2d');
    if (ctx) {
      ctx.drawImage(video, 0, 0, canvas.width, canvas.height);

      // Convert to base64
      const base64 = canvas.toDataURL('image/jpeg', 0.8);
      setLatestFrame(base64);
    }
  }, [videoRef]);

  useEffect(() => {
    if (!enabled) {
      return;
    }

    // Create hidden canvas
    if (!canvasRef.current) {
      const canvas = document.createElement('canvas');
      canvas.style.display = 'none';
      document.body.appendChild(canvas);
      canvasRef.current = canvas;
    }

    // Set up interval for capturing frames
    intervalRef.current = window.setInterval(captureFrame, interval);

    return () => {
      if (intervalRef.current !== null) {
        clearInterval(intervalRef.current);
      }
      if (canvasRef.current && canvasRef.current.parentNode) {
        canvasRef.current.parentNode.removeChild(canvasRef.current);
      }
    };
  }, [enabled, interval, captureFrame]);

  return {
    latestFrame,
    captureFrame, // Manual capture function
  };
}

