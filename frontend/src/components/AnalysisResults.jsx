import ObjectVerification from "./ObjectVerification";
import RipenessCard from "./RipenessCard";
import ProbabilityCard from "./ProbabilityCard";
import ShelfLifeCard from "./ShelfLifeCard";
import Disclaimer from "./Disclaimer";


export default function AnalysisResults({
  result
}) {

  if (!result.is_banana) {

    return (

      <section className="results-panel">

        <h2>
          Analysis Results
        </h2>

        <ObjectVerification
          result={result}
        />

      </section>
    );
  }


  return (

    <section className="results-panel">

      <div className="results-heading">

        <div>

          <h2>
            Analysis Results
          </h2>

          <p>
            Here's what our AI found about your banana
          </p>

        </div>

      </div>


      <ObjectVerification
        result={result}
      />


      <div className="analysis-grid">

        <RipenessCard
          result={result}
        />

        <ProbabilityCard
          result={result}
        />

      </div>


      <ShelfLifeCard
        result={result}
      />


      <Disclaimer />

    </section>
  );
}
