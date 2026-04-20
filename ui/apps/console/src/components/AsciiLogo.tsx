const ASCII_LOGO = [
  "       ___     ______",
  "  ____/ (_)___/_  __/__  ____  _________  _____",
  " / __  / / ___// / / _ \\/ __ \\/ ___/ __ \\/ ___/",
  "/ /_/ / (__  )/ / /  __/ / / (__  ) /_/ / /",
  "\\__,_/_/____//_/  \\___/_/ /_/____/\\____/_/",
].join("\n");

const TAGLINE = "decentralized · distributed · explicit 4D parallelism";

interface AsciiLogoProps {
  tagline?: string | false;
  className?: string;
}

export default function AsciiLogo({ tagline = TAGLINE, className = "" }: AsciiLogoProps) {
  return (
    <pre className={`ascii-logo ${className}`} aria-label="disTensor">
      <code>{ASCII_LOGO}</code>
      {tagline && <span className="ascii-logo-tagline">{tagline}</span>}
    </pre>
  );
}
