import React from "react";
import type { Species } from "../engine/types";

interface Props {
  species: Species;
  coatHex: string;
  accentHex: string;
  size?: number;
}

/**
 * Editorial stylized coat emblem representing an anonymized holdout rescue twin
 * (strictly complies with Rule 4b — never redistributes downloadable raw PetFinder photos).
 */
export const TwinCoatAvatar: React.FC<Props> = ({
  species,
  coatHex,
  accentHex,
  size = 76,
}) => {
  return (
    <svg
      width={size}
      height={size}
      viewBox="0 0 80 80"
      role="img"
      aria-label={`Stylized ${species} coat emblem`}
      className="shrink-0 rounded-[var(--radius-md)] border border-[var(--border-hairline)]"
    >
      <rect width="80" height="80" fill={accentHex || "#F3EDE3"} />
      <circle cx="40" cy="44" r="24" fill={coatHex} opacity="0.92" />
      {species === "cat" ? (
        <>
          <polygon points="20,35 25,14 37,26" fill={coatHex} />
          <polygon points="60,35 55,14 43,26" fill={coatHex} />
          <polygon points="24,31 27,19 34,27" fill="#FAF7F2" opacity="0.45" />
          <polygon points="56,31 53,19 46,27" fill="#FAF7F2" opacity="0.45" />
        </>
      ) : (
        <>
          <ellipse cx="18" cy="40" rx="8" ry="16" transform="rotate(14 18 40)" fill={coatHex} />
          <ellipse cx="62" cy="40" rx="8" ry="16" transform="rotate(-14 62 40)" fill={coatHex} />
        </>
      )}
      <circle cx="32" cy="42" r="3" fill="#FAF7F2" />
      <circle cx="48" cy="42" r="3" fill="#FAF7F2" />
      <ellipse cx="40" cy="50" rx="4.5" ry="3" fill="#FAF7F2" opacity="0.88" />
    </svg>
  );
};
