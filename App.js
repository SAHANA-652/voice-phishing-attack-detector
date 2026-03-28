import React, { useState } from 'react';
import axios from 'axios';
import './App.css';

const API_URL = 'http://localhost:5000/api/analyze';

function VishingDetectorApp() {
  const [selectedFile, setSelectedFile] = useState(null);
  const [isLoading, setIsLoading] = useState(false);
  const [result, setResult] = useState(null);
  const [error, setError] = useState(null);

  const handleFileChange = (event) => {
    const file = event.target.files[0];
    if (file) {
      setSelectedFile(file);
      setResult(null);
      setError(null);
    }
  };

  const handleAnalyze = async () => {
    if (!selectedFile) {
      setError('Please select an audio file first');
      return;
    }

    setIsLoading(true);
    setError(null);
    setResult(null);

    try {
      const formData = new FormData();
      formData.append('audio_file', selectedFile);

      const response = await axios.post(API_URL, formData, {
        headers: {
          'Content-Type': 'multipart/form-data',
        },
      });

      setResult(response.data);
    } catch (err) {
      console.error('Error analyzing audio:', err);
      setError(
        err.response?.data?.error || 
        'Failed to analyze audio. Please make sure the backend server is running.'
      );
    } finally {
      setIsLoading(false);
    }
  };

  const getClassificationColor = (classification) => {
    return classification === 'Phishing' ? '#dc3545' : '#28a745';
  };

  const formatScore = (score) => {
    if (typeof score !== 'number') return 'N/A';
    return `${(score * 100).toFixed(1)}%`;
  };

  return (
    <div className="app-container">
      <div className="app-content">
        <h1 className="app-title">🎙️ Vishing Detector</h1>
        <p className="app-subtitle">
          Upload an audio file to detect if it contains vishing (voice phishing) attempts
        </p>

        <div className="upload-section">
          <div className="file-input-wrapper">
            <label htmlFor="audio-file" className="file-label">
              Choose Audio File
            </label>
            <input
              id="audio-file"
              type="file"
              accept="audio/*"
              onChange={handleFileChange}
              disabled={isLoading}
              className="file-input"
            />
            {selectedFile && (
              <p className="file-name">Selected: {selectedFile.name}</p>
            )}
          </div>

          <button
            onClick={handleAnalyze}
            disabled={isLoading || !selectedFile}
            className="analyze-button"
          >
            {isLoading ? 'Analyzing...' : 'Analyze'}
          </button>
        </div>

        {isLoading && (
          <div className="loading-container">
            <div className="spinner"></div>
            <p>Processing audio file...</p>
          </div>
        )}

        {error && (
          <div className="error-message">
            <strong>Error:</strong> {error}
          </div>
        )}

        {result && (
          <div className="result-container">
            <div className="result-header">
              <h2>Analysis Results</h2>
            </div>

            <div className="result-content">
              <div className="classification-section">
                <h3>Classification</h3>
                <div
                  className="classification-badge"
                  style={{ color: getClassificationColor(result.classification) }}
                >
                  {result.classification}
                </div>
                {result.classification_message && (
                  <div className="classification-message">
                    {result.classification_message}
                  </div>
                )}
                {typeof result.classification_score === 'number' && (
                  <div className="classification-score">
                    {result.classification === 'Phishing'
                      ? `Phishing Confidence: ${formatScore(result.classification_score)}`
                      : `Genuine Confidence: ${formatScore(result.classification_score)}`}
                  </div>
                )}
              </div>

              <div className="keywords-section">
                <h3>Phishing Keywords Analysis</h3>
                {result.detected_keywords && result.detected_keywords.length > 0 ? (
                  <>
                    <p className="keywords-info">
                      Detected {result.keyword_count} phishing keyword(s):
                    </p>
                    <div className="keywords-list">
                      {result.detected_keywords.map((keyword, index) => (
                        <span key={index} className="keyword-tag">
                          {keyword}
                        </span>
                      ))}
                    </div>
                  </>
                ) : (
                  <p className="no-keywords-message">
                    ✓ No phishing keywords detected
                  </p>
                )}
              </div>

              <div className="transcript-section">
                <h3>Transcript</h3>
                <div className="transcript-text">{result.transcript}</div>
              </div>
            </div>
          </div>
        )}
      </div>
    </div>
  );
}

export default VishingDetectorApp;




