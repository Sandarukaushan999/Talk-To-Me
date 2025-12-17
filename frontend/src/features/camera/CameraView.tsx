import React from 'react';
import { useCameraStream } from './useCameraStream';

interface CameraViewProps {
  videoRef?: React.RefObject<HTMLVideoElement>;
  mirrored?: boolean; // Whether to mirror the video (flip horizontally)
}

export function CameraView({ videoRef: externalVideoRef, mirrored = true }: CameraViewProps = {}) {
  const internalCamera = useCameraStream();
  const videoRef = externalVideoRef || internalCamera.videoRef;
  const isActive = externalVideoRef ? true : internalCamera.isActive;
  const error = externalVideoRef ? null : internalCamera.error;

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
      {isActive && (
        <div className="absolute top-2 left-2 bg-green-500 text-white px-2 py-1 rounded text-xs font-semibold">
          Camera Active
        </div>
      )}
    </div>
  );
}
