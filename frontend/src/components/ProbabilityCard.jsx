export default function ProbabilityCard({
  result
}) {

  const probabilities =
    result.probabilities || {};


  const classes = [
    ["Unripe", "unripe"],
    ["Ripe", "ripe"],
    ["Overripe", "overripe"],
    ["Rotten", "rotten"]
  ];


  return (

    <div className="result-card">

      <div className="card-title">

        <span>◕</span>

        <h3>
          Ripeness Probabilities
        </h3>

      </div>


      <div className="probabilities">

        {classes.map(([label, key]) => {

          const value =
            probabilities[key] || 0;

          return (

            <div
              className="probability-row"
              key={key}
            >

              <span className="probability-label">
                {label}
              </span>


              <div className="progress">

                <div
                  className={`progress-bar ${key}`}
                  style={{
                    width: `${value * 100}%`
                  }}
                />

              </div>


              <span className="probability-value">

                {(value * 100).toFixed(2)}%

              </span>

            </div>

          );

        })}

      </div>

    </div>
  );
}
