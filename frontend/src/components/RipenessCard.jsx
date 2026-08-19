import {
  Banana
} from "lucide-react";


export default function RipenessCard({
  result
}) {

  const ripeness =
    result.ripeness || "Unknown";

  const confidence =
    result.ripeness_confidence || 0;


  return (

    <div className="result-card ripeness-card">

      <div className="card-title">

        <Banana size={20} />

        <h3>
          2. Ripeness Classification
        </h3>

      </div>


      <div className="ripeness-result">

        <div className="ripeness-label">
          {ripeness.toUpperCase()}
        </div>

        <div className="ripeness-confidence">

          Confidence:{" "}

          {(confidence * 100).toFixed(2)}%

        </div>

      </div>


      <div className="stage-buttons">

        {[
          "Unripe",
          "Ripe",
          "Overripe",
          "Rotten"
        ].map((stage) => (

          <span
            key={stage}
            className={
              stage.toLowerCase() ===
              ripeness.toLowerCase()
                ? "stage active"
                : "stage"
            }
          >

            {stage}

          </span>

        ))}

      </div>

    </div>
  );
}
