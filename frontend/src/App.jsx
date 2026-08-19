import { useState } from "react";

import Header from "./components/Header";
import ImageInput from "./components/ImageInput";
import AnalysisResults from "./components/AnalysisResults";
import LoadingState from "./components/LoadingState";

import { analyzeBanana } from "./services/api";

function App() {

  const [image, setImage] = useState(null);
  const [preview, setPreview] = useState(null);

  const [result, setResult] = useState(null);

  const [loading, setLoading] = useState(false);

  const [error, setError] = useState("");

  const handleImageSelect = (file) => {

    if (!file) return;

    setImage(file);

    setPreview(URL.createObjectURL(file));

    setResult(null);

    setError("");
  };


  const handleAnalyze = async () => {

    if (!image) {

      setError("Please upload or capture a banana image.");

      return;
    }

    try {

      setLoading(true);

      setError("");

      const data = await analyzeBanana(image);

      setResult(data);

    } catch (err) {

      console.error(err);

      setError(
        err.message ||
        "Something went wrong while analyzing the image."
      );

    } finally {

      setLoading(false);

    }
  };


  const resetAnalysis = () => {

    setImage(null);

    setPreview(null);

    setResult(null);

    setError("");

  };


  return (

    <div className="app">

      <Header />

      <main className="main-container">

        <section className="workspace">

          <ImageInput
            image={image}
            preview={preview}
            onImageSelect={handleImageSelect}
            onAnalyze={handleAnalyze}
            onReset={resetAnalysis}
            loading={loading}
          />

          <section className="results-area">

            {loading && <LoadingState />}

            {!loading && !result && (

              <div className="empty-results">

                <div className="empty-icon">
                  🍌
                </div>

                <h2>
                  Analysis Results
                </h2>

                <p>
                  Upload or capture a banana image
                  to begin the analysis.
                </p>

              </div>

            )}

            {!loading && result && (

              <AnalysisResults
                result={result}
              />

            )}

          </section>

        </section>

      </main>

    </div>
  );
}

export default App;
