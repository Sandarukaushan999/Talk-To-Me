interface PredictionDisplayProps {
  label: string;
  confidence: number;
  isLoading: boolean;
  error: string | null;
}

export function PredictionDisplay({ label, confidence, isLoading, error }: PredictionDisplayProps) {

  if (error) {
    return (
      <div className="p-4 bg-red-50 border border-red-200 rounded-lg">
        <p className="text-red-600 font-semibold">Error</p>
        <p className="text-red-500 text-sm mt-1">{error}</p>
      </div>
    );
  }

  return (
    <div className="space-y-4">
      <div className="bg-white p-6 rounded-lg shadow-lg border-2 border-gray-200">
        <h3 className="text-sm font-semibold text-gray-600 mb-2">Recognized Gesture</h3>
        {isLoading ? (
          <div className="flex items-center justify-center py-8">
            <div className="animate-spin rounded-full h-8 w-8 border-b-2 border-blue-600"></div>
            <span className="ml-3 text-gray-600">Processing...</span>
          </div>
        ) : label ? (
          <>
            <div className="text-4xl font-bold text-blue-600 mb-2">{label}</div>
            <div className="text-sm text-gray-500">
              Confidence: <span className="font-semibold">{(confidence * 100).toFixed(1)}%</span>
            </div>
          </>
        ) : (
          <div className="text-gray-400 text-center py-4">
            {error ? (
              <div>
                <p className="text-red-500 font-semibold mb-2">Prediction Error</p>
                <p className="text-sm">{error}</p>
                <p className="text-xs mt-2 text-gray-500">
                  Make sure the backend is running and a model is trained.
                </p>
              </div>
            ) : (
              <div>
                <p>No prediction yet. Perform a gesture in front of the camera.</p>
                <p className="text-xs mt-2 text-gray-500">
                  Note: A trained model is required for gesture recognition.
                </p>
              </div>
            )}
          </div>
        )}
      </div>

      {label && (
        <div className="bg-gray-50 p-4 rounded-lg">
          <div className="flex items-center justify-between">
            <span className="text-sm text-gray-600">Confidence Level</span>
            <span className="text-sm font-semibold text-gray-800">
              {(confidence * 100).toFixed(1)}%
            </span>
          </div>
          <div className="mt-2 w-full bg-gray-200 rounded-full h-2">
            <div
              className="bg-blue-600 h-2 rounded-full transition-all duration-300"
              style={{ width: `${confidence * 100}%` }}
            ></div>
          </div>
        </div>
      )}
    </div>
  );
}

