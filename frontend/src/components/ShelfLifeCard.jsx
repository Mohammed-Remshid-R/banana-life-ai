import {
  CalendarClock
} from "lucide-react";


export default function ShelfLifeCard({
  result
}) {

  const days =
    Number(result.remaining_days || 0);

  const hours =
    days * 24;


  return (

    <div className="shelf-life-card">

      <div className="card-title">

        <CalendarClock size={20} />

        <h3>
          3. Estimated Remaining Shelf Life
        </h3>

      </div>


      <div className="shelf-life-content">

        <div className="shelf-main">

          <div className="calendar-icon">

            <CalendarClock size={30} />

          </div>


          <div>

            <div className="days">

              {days.toFixed(2)} days

            </div>

            <div className="hours">

              ≈ {hours.toFixed(2)} hours

            </div>

          </div>

        </div>


        <div className="shelf-description">

          The banana is estimated to have
          approximately

          <strong>
            {" "}{days.toFixed(1)} days
          </strong>

          {" "}of remaining shelf life.

        </div>

      </div>

    </div>
  );
}
