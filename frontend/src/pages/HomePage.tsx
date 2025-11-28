import { useState } from 'react';
import { CameraView } from '../features/camera/CameraView';
import { PredictionDisplay } from '../features/prediction/PredictionDisplay';
import { useCameraStream } from '../features/camera/useCameraStream';
import { useFrameCapture } from '../features/camera/useFrameCapture';
import { useTextToSpeech } from '../features/tts/useTextToSpeech';
import { usePrediction } from '../features/prediction/usePrediction';

export function HomePage() {
  const { videoRef } = useCameraStream();
  const { latestFrame } = useFrameCapture(videoRef, { interval: 1000, enabled: true });
  const { label } = usePrediction({ imageBase64: latestFrame, enabled: true });
  const [ttsEnabled, setTtsEnabled] = useState(true);
  
  // Text-to-speech hook
  useTextToSpeech({
    text: label,
    enabled: ttsEnabled && label !== '',
    debounceMs: 1000,
  });

  return (
    <div className="min-h-screen bg-gradient-to-br from-blue-50 to-indigo-100 p-4">
      <div className="max-w-7xl mx-auto">
        <header className="text-center mb-8">
          <h1 className="text-4xl font-bold text-gray-800 mb-2">Talk To Me</h1>
          <p className="text-gray-600">Sign Language Recognition System</p>
        </header>

        <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
          {/* Left: Camera View */}
          <div className="bg-white rounded-lg shadow-lg p-4">
            <h2 className="text-xl font-semibold text-gray-700 mb-4">Camera Feed</h2>
            <div className="aspect-video">
              <CameraView videoRef={videoRef} />
            </div>
          </div>

          {/* Right: Prediction Display */}
          <div className="bg-white rounded-lg shadow-lg p-4">
            <div className="flex items-center justify-between mb-4">
              <h2 className="text-xl font-semibold text-gray-700">Recognition</h2>
              <label className="flex items-center space-x-2 cursor-pointer">
                <input
                  type="checkbox"
                  checked={ttsEnabled}
                  onChange={(e) => setTtsEnabled(e.target.checked)}
                  className="w-4 h-4 text-blue-600 rounded focus:ring-blue-500"
                />
                <span className="text-sm text-gray-600">Text-to-Speech</span>
              </label>
            </div>
            <PredictionDisplay imageBase64={latestFrame} enabled={true} />
          </div>
        </div>

        <footer className="mt-8 text-center text-gray-500 text-sm">
          <p>Perform sign language gestures in front of the camera to see recognition results.</p>
        </footer>
      </div>
    </div>
  );
}

