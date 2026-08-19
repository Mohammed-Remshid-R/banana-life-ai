import {
  CheckCircle,
  ShieldCheck,
  XCircle
} from "lucide-react";


export default function ObjectVerification({
  result
}) {

  const banana = result.is_banana;

  return (

    <div
      className={`verification-card ${
        banana ? "verified" : "rejected"
      }`}
    >

      <div className="verification-icon">

        {banana
          ? <CheckCircle size={28} />
          : <XCircle size={28} />
        }

      </div>


      <div className="verification-content">

        <span className="step-label">
          1. Object Verification
        </span>

        <h3>

          {banana
            ? "Banana Detected!"
            : "Not a Banana"
          }

        </h3>

        <p>

          Confidence:{" "}

          <strong>
            {(
              result.object_confidence * 100
            ).toFixed(2)}
            %
          </strong>

        </p>

        <small>

          {banana
            ? "The image contains a banana. Proceeding with ripeness and shelf-life analysis."
            : "Please upload an image containing a banana."
          }

        </small>

      </div>


      <ShieldCheck
        className="verification-shield"
        size={55}
      />

    </div>
  );
}
