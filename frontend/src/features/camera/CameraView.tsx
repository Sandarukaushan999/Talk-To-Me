import React, { useEffect, useRef } from 'react';
import { useCameraStream } from './useCameraStream';
import type { HandLandmarks } from '../../api/predictionApi';

interface CameraViewProps {
  videoRef?: React.RefObject<HTMLVideoElement>;
  mirrored?: boolean; // Whether to mirror the video (flip horizontally)
  landmarks?: HandLandmarks | null; // Optional hand landmarks to draw over the video
}

// MediaPipe Hands landmark indices for drawing connections (same as training)
const HAND_CONNECTIONS: Array<[number, number]> = [
  // Thumb
  [0, 1],
  [1, 2],
  [2, 3],
  [3, 4],
  // Index finger
  [0, 5],
  [5, 6],
  [6, 7],
  [7, 8],
  // Middle finger
  [0, 9],
  [9, 10],
  [10, 11],
  [11, 12],
  // Ring finger
  [0, 13],
  [13, 14],
  [14, 15],
  [15, 16],
  // Pinky
  [0, 17],
  [17, 18],
  [18, 19],
  [19, 20],
  // Across the palm for extra structure
  [5, 9],
  [9, 13],
  [13, 17],
];

export function CameraView({
  videoRef: externalVideoRef,
  mirrored = true,
  landmarks = null,
}: CameraViewProps = {}) {
  const internalCamera = useCameraStream();
  const videoRef = externalVideoRef || internalCamera.videoRef;
  const isActive = externalVideoRef ? true : internalCamera.isActive;
  const error = externalVideoRef ? null : internalCamera.error;

  const canvasRef = useRef<HTMLCanvasElement | null>(null);

  // Draw hand landmarks overlay whenever landmarks or video size change
  useEffect(() => {
    const video = videoRef?.current;
    const canvas = canvasRef.current;

    if (!video || !canvas) {
      return;
    }

    // Function to update canvas size and draw
    const updateCanvas = () => {
      const width = video.videoWidth || video.clientWidth || 640;
      const height = video.videoHeight || video.clientHeight || 480;

      if (width === 0 || height === 0) {
        // Wait for video to load
        requestAnimationFrame(updateCanvas);
        return;
      }

      // Only resize if dimensions changed
      if (canvas.width !== width || canvas.height !== height) {
        canvas.width = width;
        canvas.height = height;
      }

      const ctx = canvas.getContext('2d');
      if (!ctx) {
        return;
      }

      // Clear previous frame
      ctx.clearRect(0, 0, canvas.width, canvas.height);

      if (!landmarks) {
        return;
      }

      const drawHand = (
        points: NonNullable<HandLandmarks['left']>,
        color: string
      ) => {
        if (!points || points.length === 0) return;

        ctx.strokeStyle = color;
        ctx.lineWidth = 2;

        // Draw connections
        HAND_CONNECTIONS.forEach(([startIdx, endIdx]) => {
          const start = points[startIdx];
          const end = points[endIdx];
          if (!start || !end) return;

          let x1 = start.x * canvas.width;
          let y1 = start.y * canvas.height;
          let x2 = end.x * canvas.width;
          let y2 = end.y * canvas.height;

          // Mirror horizontally if video is mirrored
          if (mirrored) {
            x1 = canvas.width - x1;
            x2 = canvas.width - x2;
          }

          ctx.beginPath();
          ctx.moveTo(x1, y1);
          ctx.lineTo(x2, y2);
          ctx.stroke();
        });

        // Draw keypoints as small circles
        ctx.fillStyle = color;
        points.forEach((pt) => {
          let x = pt.x * canvas.width;
          let y = pt.y * canvas.height;
          if (mirrored) {
            x = canvas.width - x;
          }
          const radius = 3;
          ctx.beginPath();
          ctx.arc(x, y, radius, 0, Math.PI * 2);
          ctx.fill();
        });
      };

      if (landmarks.left && landmarks.left.length > 0) {
        drawHand(landmarks.left, '#10B981'); // emerald for left hand
      }
      if (landmarks.right && landmarks.right.length > 0) {
        drawHand(landmarks.right, '#3B82F6'); // blue for right hand
      }
    };

    // Initial draw
    updateCanvas();

    // Redraw on video metadata loaded (dimensions available)
    const handleLoadedMetadata = () => {
      updateCanvas();
    };

    video.addEventListener('loadedmetadata', handleLoadedMetadata);
    
    // Also redraw periodically to catch dimension changes
    const intervalId = setInterval(updateCanvas, 100);

    return () => {
      video.removeEventListener('loadedmetadata', handleLoadedMetadata);
      clearInterval(intervalId);
    };
  }, [landmarks, mirrored, videoRef]);

  if (error) {
    return (
      <div className="flex items-center justify-center h-full bg-gray-100 rounded-lg">
        <div className="text-center p-4">
          <p className="text-red-600 font-semibold">Camera Error</p>
          <p className="text-gray-600 text-sm mt-2">{error}</p>
          <p className="text-gray-500 text-xs mt-2">
            Please allow camera access and refresh the page.
          </p>
        </div>
      </div>
    );
  }

  return (
    <div className="relative w-full h-full bg-black rounded-lg overflow-hidden">
      <video
        ref={videoRef}
        autoPlay
        playsInline
        muted
        className="w-full h-full object-cover"
        style={{
          transform: mirrored ? 'scaleX(-1)' : 'none',
        }}
      />
      {/* Canvas overlay for drawing hand landmarks */}
      <canvas
        ref={canvasRef}
        className="absolute inset-0 w-full h-full pointer-events-none"
      />
      {isActive && (
        <div className="absolute top-2 left-2 bg-green-500 text-white px-2 py-1 rounded text-xs font-semibold">
          Camera Active
        </div>
      )}
    </div>
  );
}
