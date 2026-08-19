import { useRef, useState } from "react";
import {
  Upload,
  Camera,
  Search,
  X
} from "lucide-react";
import WebcamModal from "./WebcamModal";


export default function ImageInput({
  image,
  preview,
  onImageSelect,
  onAnalyze,
  onReset,
  loading
}) {

  const fileInputRef = useRef(null);
  const [dragActive, setDragActive] = useState(false);
  const [showWebcam, setShowWebcam] = useState(false);


  const handleFile = (file) => {
    if (!file) return;
    const allowed = [
      "image/jpeg",
      "image/jpg",
      "image/png",
      "image/webp"
    ];
    if (!allowed.includes(file.type)) {
      alert("Please select a JPG, JPEG, PNG or WEBP image.");
      return;
    }
    onImageSelect(file);
  };


  const handleDrop = (e) => {
    e.preventDefault();
    setDragActive(false);
    const file = e.dataTransfer.files[0];
    handleFile(file);
  };


  return (
    <section className="input-card">

      <div className="section-title">
        <span>▣</span>
        <h2>1. Provide Image</h2>
      </div>


      <div className="input-actions">
        <button
          className="upload-button"
          onClick={() => fileInputRef.current?.click()}
        >
          <Upload size={18} />
          Upload Image
        </button>

        <button
          className="camera-button"
          onClick={() => setShowWebcam(true)}
        >
          <Camera size={18} />
          Take Photo
        </button>
      </div>


      <input
        ref={fileInputRef}
        type="file"
        accept="image/jpeg,image/jpg,image/png,image/webp"
        hidden
        onChange={(e) => handleFile(e.target.files[0])}
      />


      {!preview && (
        <div
          className={`drop-zone ${dragActive ? "drag-active" : ""}`}
          onDragOver={(e) => {
            e.preventDefault();
            setDragActive(true);
          }}
          onDragLeave={() => setDragActive(false)}
          onDrop={handleDrop}
          onClick={() => fileInputRef.current?.click()}
        >
          <Upload size={32} />
          <h3>Drop your banana image here</h3>
          <p>or click to browse</p>
        </div>
      )}


      {preview && (
        <div className="preview-container">
          <img
            src={preview}
            alt="Banana preview"
            className="banana-preview"
          />
          <div className="image-name">
            {image?.name}
            <button onClick={onReset} className="remove-image">
              <X size={15} />
              Change Image
            </button>
          </div>
        </div>
      )}


      <button
        className="analyze-button"
        onClick={onAnalyze}
        disabled={!image || loading}
      >
        <Search size={19} />
        {loading ? "Analyzing..." : "Analyze Banana"}
      </button>


      <p className="supported">
        Supported formats: JPG, JPEG, PNG, WEBP
        <br />
        Maximum size: 10MB
      </p>


      {showWebcam && (
        <WebcamModal
          onCapture={(file) => onImageSelect(file)}
          onClose={() => setShowWebcam(false)}
        />
      )}

    </section>
  );
}
