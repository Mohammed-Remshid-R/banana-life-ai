import {
  Menu,
  Moon
} from "lucide-react";

export default function Header() {

  return (

    <header className="header">

      <div className="brand">

        <div className="brand-icon">
          🍌
        </div>

        <div>

          <h1>
            Banana Life AI
          </h1>

          <p>
            AI-powered banana ripeness & shelf-life estimation
          </p>

        </div>

      </div>


      <nav className="desktop-nav">

        <a className="active">
          Home
        </a>

        <a>
          About
        </a>

        <a>
          How it Works
        </a>

        <button className="theme-button">
          <Moon size={17} />
        </button>

      </nav>


      <button className="mobile-menu">

        <Menu size={25} />

      </button>

    </header>
  );
}
