import React, { useId } from "react";
import type { Species } from "../engine/types";

interface Props {
  species: Species;
  coatHex: string;
  accentHex: string;
  coat?: string;
  breed?: string;
  name?: string;
  size?: number;
}

function parseHex(hex: string): [number, number, number] {
  const clean = (hex || "#8E8A84").replace("#", "").trim();
  if (clean.length === 3) {
    return [
      parseInt(clean[0] + clean[0], 16) || 140,
      parseInt(clean[1] + clean[1], 16) || 135,
      parseInt(clean[2] + clean[2], 16) || 130,
    ];
  }
  const n = parseInt(clean.slice(0, 6), 16);
  if (Number.isNaN(n)) return [142, 138, 132];
  return [(n >> 16) & 255, (n >> 8) & 255, n & 255];
}

function toHex(r: number, g: number, b: number): string {
  const clamp = (v: number) => Math.max(0, Math.min(255, Math.round(v)));
  return (
    "#" +
    [clamp(r), clamp(g), clamp(b)]
      .map((v) => v.toString(16).padStart(2, "0"))
      .join("")
  );
}

function mixHex(hexA: string, hexB: string, t: number): string {
  const [r1, g1, b1] = parseHex(hexA);
  const [r2, g2, b2] = parseHex(hexB);
  return toHex(r1 + (r2 - r1) * t, g1 + (g2 - g1) * t, b1 + (b2 - b1) * t);
}

function luminance(hex: string): number {
  const [r, g, b] = parseHex(hex).map((v) => v / 255);
  return 0.2126 * r + 0.7152 * g + 0.0722 * b;
}

function hashSeed(input: string): number {
  let h = 2166136261;
  for (let i = 0; i < input.length; i++) {
    h ^= input.charCodeAt(i);
    h = Math.imul(h, 16777619);
  }
  return Math.abs(h);
}

/**
 * Boutique editorial illustrated pet portrait emblem for anonymized holdout rescue twins
 * (strictly complies with Rule 4b — never redistributes downloadable raw PetFinder photos).
 */
export const TwinCoatAvatar: React.FC<Props> = ({
  species,
  coatHex,
  accentHex,
  coat = "",
  breed = "",
  name = "",
  size = 76,
}) => {
  const reactUid = useId().replace(/[^a-zA-Z0-9_-]/g, "");
  const seed = hashSeed(`${species}|${coatHex}|${accentHex}|${coat}|${breed}|${name}`);
  // Combine React useId + content hash + size so multiple SSR or client SVG instances never share gradient IDs
  const uid = `${reactUid}-${seed.toString(36)}-${size}`;

  const rawPrimary = coatHex || "#9A8F84";
  const rawSecondary = accentHex || "#F4ECE0";
  const lum = luminance(rawPrimary);
  const isVeryDark = lum < 0.24;
  const isVeryLight = lum > 0.82;
  const isGrayCoat = /gray|grey/i.test(coat) || (Math.abs(parseHex(rawPrimary)[0] - parseHex(rawPrimary)[2]) < 14 && lum >= 0.24 && lum <= 0.75);

  // Rich editorial coat tones (lifted slightly on ultra-black so facial sculpting stays legible)
  const baseCoat = isVeryDark ? mixHex(rawPrimary, "#46403C", 0.26) : rawPrimary;
  const coatLight = mixHex(baseCoat, "#FFF7EA", isVeryDark ? 0.18 : 0.22);
  const coatDeep = mixHex(baseCoat, "#1E1713", isVeryLight ? 0.2 : 0.34);
  const outlineStroke = isVeryLight ? "#C2B19B" : mixHex(baseCoat, "#1C1511", 0.48);

  const secondaryIsBackdropDefault =
    rawSecondary.toUpperCase() === "#F4ECE0" || rawSecondary.toUpperCase() === "#F3EDE3";
  const secondaryColor = secondaryIsBackdropDefault
    ? mixHex(baseCoat, "#FAF4EA", 0.7)
    : rawSecondary;

  const isTuxedoCat =
    species === "cat" &&
    (/tuxedo/i.test(breed) ||
      (isVeryDark && /white|cream/i.test(coat)) ||
      (isVeryLight && /black/i.test(coat) && luminance(rawSecondary) < 0.3));

  const hasBicolor =
    !isTuxedoCat &&
    (coat.includes("/") ||
      /calico|spotted|patch|bicolor/i.test(`${coat} ${breed}`) ||
      (!secondaryIsBackdropDefault && Math.abs(luminance(rawSecondary) - lum) > 0.16));

  const isTabby =
    species === "cat" &&
    !isTuxedoCat &&
    (/tabby|tiger|domestic|shorthair|short hair|gray|grey|golden|yellow|brown/i.test(
      `${coat} ${breed}`
    ) ||
      (!isVeryDark && !isVeryLight));

  // Breed-specific canine silhouettes
  const isShepherdType =
    species === "dog" &&
    /shepherd|husky|doberman|akita|malinois/i.test(breed);
  const isPointedEarDog =
    species === "dog" &&
    (isShepherdType || /corgi|spitz|shiba|chihuahua|terrier|collie/i.test(breed));
  const isGoldenFeathered =
    species === "dog" &&
    !isPointedEarDog &&
    /golden|retriever|spaniel|setter|poodle|shih|maltese|long/i.test(`${breed} ${coat}`);

  // Muzzle & whisker-pad palette — crisp separation on gray & dark coats
  const muzzleColor = isTuxedoCat
    ? "#FAF6EE"
    : isGrayCoat
      ? "#E2E0DC"
      : isVeryDark
        ? mixHex(secondaryColor, "#F0DFC8", 0.56)
        : isVeryLight
          ? "#F1E4D3"
          : mixHex(baseCoat, "#FDF6EC", 0.72);

  const chestBibColor = isTuxedoCat
    ? "#FAF6EE"
    : hasBicolor
      ? mixHex(secondaryColor, "#FBF6EE", 0.48)
      : isGrayCoat
        ? "#E5E3DF"
        : mixHex(baseCoat, "#FAF3E8", 0.68);

  // Rescue collar alternating between TwinPaw deep teal & terracotta
  const collarColor = seed % 2 === 0 ? "#1B6655" : "#C85531";
  const collarDeep = seed % 2 === 0 ? "#12463A" : "#973A1D";

  // Iris palette tuned for high contrast even on charcoal tuxedo fur
  const catIris = isTuxedoCat
    ? "#679B60"
    : isVeryLight
      ? "#4A7E9B"
      : isGrayCoat
        ? "#5E8B5A"
        : isVeryDark
          ? "#C98D3B"
          : "#B97932";

  const earInnerColor = isVeryDark ? "#C49288" : isGrayCoat ? "#DFB3AA" : "#E8B1A2";
  const catNoseColor = isTuxedoCat
    ? "#DF8F88"
    : isVeryDark
      ? "#6A544C"
      : "#D48078";

  const dogShowsTongue = species === "dog" && !isShepherdType && !isGoldenFeathered && seed % 2 === 0;
  const flipPatch = seed % 2 === 1;

  return (
    <svg
      width={size}
      height={size}
      viewBox="0 0 120 120"
      role="img"
      aria-label={`Editorial ${species} portrait emblem${name ? ` for ${name}` : ""}`}
      className="shrink-0 rounded-[var(--radius-md)] border border-[var(--border-hairline)] shadow-xs"
    >
      <defs>
        <linearGradient id={`bg-${uid}`} x1="0" y1="0" x2="1" y2="1">
          <stop offset="0%" stopColor="#FCF8F1" />
          <stop offset="100%" stopColor="#ECE1D0" />
        </linearGradient>
        <radialGradient id={`halo-${uid}`} cx="50%" cy="46%" r="48%">
          <stop offset="0%" stopColor="#FFFFFF" stopOpacity="0.86" />
          <stop offset="72%" stopColor="#F5EBDC" stopOpacity="0.32" />
          <stop offset="100%" stopColor="#E6D7C2" stopOpacity="0" />
        </radialGradient>
        <linearGradient id={`coat-${uid}`} x1="0.2" y1="0" x2="0.8" y2="1">
          <stop offset="0%" stopColor={coatLight} />
          <stop offset="56%" stopColor={baseCoat} />
          <stop offset="100%" stopColor={coatDeep} />
        </linearGradient>
        <linearGradient id={`ear-${uid}`} x1="0.5" y1="0" x2="0.5" y2="1">
          <stop offset="0%" stopColor={baseCoat} />
          <stop offset="100%" stopColor={coatDeep} />
        </linearGradient>
        <clipPath id={`frame-${uid}`}>
          <rect x="0" y="0" width="120" height="120" rx="18" />
        </clipPath>
        <clipPath id={`body-${uid}`}>
          <path d="M23,122 C24,95 39,83 60,83 C81,83 96,95 97,122 Z" />
        </clipPath>
        <clipPath id={`head-cat-${uid}`}>
          <path d="M60,32 C79,32 93,45 92,62 C91,77 78,88 60,88 C42,88 29,77 28,62 C27,45 41,32 60,32 Z" />
        </clipPath>
        <clipPath id={`head-dog-${uid}`}>
          <path
            d={
              isGoldenFeathered
                ? "M60,29 C80,29 91,42 90,60 C89,76 77,87 60,87 C43,87 31,76 30,60 C29,42 40,29 60,29 Z"
                : "M60,30 C78,30 89,42 88,59 C87,75 76,87 60,87 C44,87 33,75 32,59 C31,42 42,30 60,30 Z"
            }
          />
        </clipPath>
      </defs>

      <g clipPath={`url(#frame-${uid})`}>
        {/* Warm studio paper backdrop & soft sunlit halo */}
        <rect width="120" height="120" fill={`url(#bg-${uid})`} />
        <circle cx="60" cy="54" r="46" fill={`url(#halo-${uid})`} />
        <circle
          cx="60"
          cy="58"
          r="46"
          fill="none"
          stroke="#D8C7B0"
          strokeWidth="1"
          strokeOpacity="0.55"
        />

        {/* Soft shoulders & chest */}
        <path
          d="M23,122 C24,95 39,83 60,83 C81,83 96,95 97,122 Z"
          fill={`url(#coat-${uid})`}
          stroke={outlineStroke}
          strokeWidth="1.2"
          strokeOpacity="0.5"
        />
        <g clipPath={`url(#body-${uid})`}>
          {/* Soft fluffy chest ruff */}
          <path
            d="M44,86 Q60,99 76,86 C75,103 69,114 60,118 C51,114 45,103 44,86 Z"
            fill={chestBibColor}
            opacity="0.94"
          />
          {/* Rescue collar wrapped gracefully down the neck/shoulder curve */}
          <path
            d="M32,87 Q60,104 88,87"
            fill="none"
            stroke={collarDeep}
            strokeWidth="7.5"
            strokeLinecap="round"
          />
          <path
            d="M32,86.2 Q60,103.2 88,86.2"
            fill="none"
            stroke={collarColor}
            strokeWidth="5"
            strokeLinecap="round"
          />
        </g>

        {species === "cat" ? (
          <>
            {/* Sculpted feline ears */}
            <path
              d="M31,51 C25,36 26,20 32,17 C37,15 47,24 51,34 Z"
              fill={`url(#ear-${uid})`}
              stroke={outlineStroke}
              strokeWidth="1.2"
              strokeLinejoin="round"
            />
            <path
              d="M89,51 C95,36 94,20 88,17 C83,15 73,24 69,34 Z"
              fill={`url(#ear-${uid})`}
              stroke={outlineStroke}
              strokeWidth="1.2"
              strokeLinejoin="round"
            />
            <path
              d="M33,45 C30,35 31,24 34,22 C37,21 43,27 46,35 Z"
              fill={earInnerColor}
              opacity="0.76"
            />
            <path
              d="M87,45 C90,35 89,24 86,22 C83,21 77,27 74,35 Z"
              fill={earInnerColor}
              opacity="0.76"
            />

            {/* Feline head */}
            <path
              d="M60,32 C79,32 93,45 92,62 C91,77 78,88 60,88 C42,88 29,77 28,62 C27,45 41,32 60,32 Z"
              fill={`url(#coat-${uid})`}
              stroke={outlineStroke}
              strokeWidth="1.3"
            />

            {/* Clipped coat markings inside feline head */}
            <g clipPath={`url(#head-cat-${uid})`}>
              {isTuxedoCat && (
                /* Classic symmetric tuxedo white nose blaze, muzzle & chin */
                <path
                  d="M60,52 C56,59 49,64 41,69 C41,82 49,89 60,89 C71,89 79,82 79,69 C71,64 64,59 60,52 Z"
                  fill="#FAF6EE"
                  opacity="0.96"
                />
              )}
              {hasBicolor && (
                <>
                  <ellipse
                    cx={flipPatch ? 78 : 42}
                    cy="42"
                    rx="23"
                    ry="19"
                    fill={secondaryColor}
                    opacity="0.54"
                  />
                  <path
                    d="M44,68 C48,60 54,59 60,62 C66,59 72,60 76,68 C75,82 68,88 60,88 C52,88 45,82 44,68 Z"
                    fill={muzzleColor}
                    opacity="0.88"
                  />
                </>
              )}
              {isTabby && (
                <g stroke={coatDeep} strokeLinecap="round" fill="none" opacity="0.68">
                  {/* Distinct editorial tabby 'M' forehead stripes & cheek bars */}
                  <path d="M60,33 L60,45" strokeWidth="2.6" />
                  <path d="M51.5,35 Q54,41 55.2,45.5" strokeWidth="2.3" />
                  <path d="M68.5,35 Q66,41 64.8,45.5" strokeWidth="2.3" />
                  <path d="M29,58 Q35,59.5 39,61.5" strokeWidth="2" />
                  <path d="M30,65 Q35,65.5 39,66.5" strokeWidth="1.8" />
                  <path d="M91,58 Q85,59.5 81,61.5" strokeWidth="2" />
                  <path d="M90,65 Q85,65.5 81,66.5" strokeWidth="1.8" />
                </g>
              )}
              {/* Soft dual cat whisker pads (natural feline contour, not a flat oval) */}
              {!isTuxedoCat && !hasBicolor && (
                <g fill={muzzleColor} opacity="0.86">
                  <ellipse cx="53.5" cy="72.5" rx="9.2" ry="7.2" />
                  <ellipse cx="66.5" cy="72.5" rx="9.2" ry="7.2" />
                  <ellipse cx="60" cy="78" rx="9" ry="5.5" />
                </g>
              )}
              {/* Subtle warm cheek blush */}
              <ellipse cx="38" cy="69" rx="5.2" ry="3" fill="#E39988" opacity="0.26" />
              <ellipse cx="82" cy="69" rx="5.2" ry="3" fill="#E39988" opacity="0.26" />
            </g>

            {/* Refined editorial feline eyes (subtle rim on dark fur + delicate catchlights) */}
            {[45.5, 74.5].map((cx, idx) => (
              <g key={cx}>
                <ellipse
                  cx={cx}
                  cy="58"
                  rx="6"
                  ry="6.3"
                  fill={catIris}
                  stroke={isVeryDark ? "#D7C9B4" : "#2B221D"}
                  strokeWidth={isVeryDark ? "0.9" : "0.6"}
                  strokeOpacity={isVeryDark ? "0.65" : "0.4"}
                />
                <ellipse cx={cx} cy="58.2" rx="3.4" ry="4.6" fill="#1B1512" />
                {/* Refined smaller specular catchlights */}
                <circle cx={cx - 1.6} cy="56" r="1.35" fill="#FFFDF8" />
                <circle cx={cx + 1.5} cy="60.1" r="0.6" fill="#FFFDF8" opacity="0.8" />
                <path
                  d={
                    idx === 0
                      ? "M39,55.8 Q45.5,50.5 51.8,55.2"
                      : "M68.2,55.2 Q74.5,50.5 81,55.8"
                  }
                  fill="none"
                  stroke={isVeryDark ? "#120F0D" : "#281F1A"}
                  strokeWidth="1.5"
                  strokeLinecap="round"
                />
              </g>
            ))}

            {/* Delicate feline nose & warm smile */}
            <path
              d="M56.6,66.2 Q60,64.8 63.4,66.2 Q62.1,69.8 60,70.5 Q57.9,69.8 56.6,66.2 Z"
              fill={catNoseColor}
            />
            <ellipse cx="59.3" cy="66.7" rx="1.4" ry="0.6" fill="#FFF8F4" opacity="0.55" />
            <path
              d="M60,70.4 L60,73.2 M60,73.2 Q56.5,76.7 52.5,74.4 M60,73.2 Q63.5,76.7 67.5,74.4"
              fill="none"
              stroke="#3B2E28"
              strokeWidth="1.5"
              strokeLinecap="round"
              strokeLinejoin="round"
            />

            {/* Crisp readable whiskers at 76px */}
            <g stroke="#4D463F" strokeWidth="1.25" strokeLinecap="round" opacity="0.64">
              <path d="M21,64 Q30,65 37,67" />
              <path d="M20,70 Q29,70 36,70.5" />
              <path d="M22,76 Q30,74.5 37,73.5" />
              <path d="M99,64 Q90,65 83,67" />
              <path d="M100,70 Q91,70 84,70.5" />
              <path d="M98,76 Q90,74.5 83,73.5" />
            </g>
          </>
        ) : (
          <>
            {/* Breed-differentiated canine ears */}
            {isPointedEarDog ? (
              <>
                <path
                  d="M34,47 C27,31 28,15 35,13 C41,12 49,22 53,33 Z"
                  fill={`url(#ear-${uid})`}
                  stroke={outlineStroke}
                  strokeWidth="1.2"
                  strokeLinejoin="round"
                />
                <path
                  d="M86,47 C93,31 92,15 85,13 C79,12 71,22 67,33 Z"
                  fill={`url(#ear-${uid})`}
                  stroke={outlineStroke}
                  strokeWidth="1.2"
                  strokeLinejoin="round"
                />
                <path
                  d="M36,42 C32,31 33,20 37,18 C40,18 45,24 48,33 Z"
                  fill={earInnerColor}
                  opacity="0.68"
                />
                <path
                  d="M84,42 C88,31 87,20 83,18 C80,18 75,24 72,33 Z"
                  fill={earInnerColor}
                  opacity="0.68"
                />
              </>
            ) : isGoldenFeathered ? (
              /* Feathered wavy Golden Retriever / Spaniel ears */
              <>
                <path
                  d="M36,36 C21,38 14,52 16,69 C17,77 21,82 27,82 C31,82 34,76 35,69 C36,61 36,50 38,42 Z"
                  fill={`url(#ear-${uid})`}
                  stroke={outlineStroke}
                  strokeWidth="1.2"
                  strokeLinejoin="round"
                />
                <path
                  d="M84,36 C99,38 106,52 104,69 C103,77 99,82 93,82 C89,82 86,76 85,69 C84,61 84,50 82,42 Z"
                  fill={`url(#ear-${uid})`}
                  stroke={outlineStroke}
                  strokeWidth="1.2"
                  strokeLinejoin="round"
                />
                <path d="M20,66 Q24,72 28,77" fill="none" stroke={coatLight} strokeWidth="1.4" opacity="0.55" strokeLinecap="round" />
                <path d="M100,66 Q96,72 92,77" fill="none" stroke={coatLight} strokeWidth="1.4" opacity="0.55" strokeLinecap="round" />
              </>
            ) : (
              /* Velvety folded shelter-pup ears */
              <>
                <path
                  d="M36,39 C23,41 16,54 19,69 C21,77 28,78 33,71 C36,65 36,53 38,45 Z"
                  fill={`url(#ear-${uid})`}
                  stroke={outlineStroke}
                  strokeWidth="1.2"
                  strokeLinejoin="round"
                />
                <path
                  d="M84,39 C97,41 104,54 101,69 C99,77 92,78 87,71 C84,65 84,53 82,45 Z"
                  fill={`url(#ear-${uid})`}
                  stroke={outlineStroke}
                  strokeWidth="1.2"
                  strokeLinejoin="round"
                />
              </>
            )}

            {/* Canine head */}
            <path
              d={
                isGoldenFeathered
                  ? "M60,29 C80,29 91,42 90,60 C89,76 77,87 60,87 C43,87 31,76 30,60 C29,42 40,29 60,29 Z"
                  : "M60,30 C78,30 89,42 88,59 C87,75 76,87 60,87 C44,87 33,75 32,59 C31,42 42,30 60,30 Z"
              }
              fill={`url(#coat-${uid})`}
              stroke={outlineStroke}
              strokeWidth="1.3"
            />

            {/* Clipped canine coat markings & snout */}
            <g clipPath={`url(#head-dog-${uid})`}>
              {isShepherdType ? (
                /* Classic Shepherd dark crown saddle + soft dark snout bridge */
                <>
                  <path
                    d="M34,30 C44,44 52,50 60,50 C68,50 76,44 86,30 L88,48 C77,51 69,56 60,56 C51,56 43,51 32,48 Z"
                    fill="#2D2520"
                    opacity="0.72"
                  />
                  <path
                    d="M44,67 C44,57 51,53 60,53 C69,53 76,57 76,67 C76,78 69,85 60,85 C51,85 44,78 44,67 Z"
                    fill={muzzleColor}
                    opacity="0.88"
                  />
                  <ellipse cx="60" cy="61" rx="11" ry="7.5" fill="#2D2520" opacity="0.45" />
                </>
              ) : (
                <>
                  {hasBicolor && (
                    <ellipse
                      cx={flipPatch ? 73 : 47}
                      cy="53"
                      rx="15"
                      ry="14"
                      fill={secondaryColor}
                      opacity="0.48"
                    />
                  )}
                  <path
                    d="M43,67 C43,57 51,54 60,54 C69,54 77,57 77,67 C77,78 69,85 60,85 C51,85 43,78 43,67 Z"
                    fill={muzzleColor}
                    opacity="0.88"
                  />
                </>
              )}

              {/* Warm tan brow pips on dark/Shepherd dogs */}
              {(isVeryDark || isShepherdType || lum < 0.45) && (
                <>
                  <ellipse
                    cx="46"
                    cy="45.5"
                    rx="3.9"
                    ry="2"
                    transform="rotate(-12 46 45.5)"
                    fill="#DEB07B"
                    opacity="0.88"
                  />
                  <ellipse
                    cx="74"
                    cy="45.5"
                    rx="3.9"
                    ry="2"
                    transform="rotate(12 74 45.5)"
                    fill="#DEB07B"
                    opacity="0.88"
                  />
                </>
              )}

              {/* Subtle golden cheek tufts on feathered dogs */}
              {isGoldenFeathered && (
                <>
                  <ellipse cx="36" cy="66" rx="7" ry="10" fill={coatLight} opacity="0.35" />
                  <ellipse cx="84" cy="66" rx="7" ry="10" fill={coatLight} opacity="0.35" />
                </>
              )}
              <ellipse cx="39" cy="68" rx="4.8" ry="2.8" fill="#E39988" opacity="0.22" />
              <ellipse cx="81" cy="68" rx="4.8" ry="2.8" fill="#E39988" opacity="0.22" />
            </g>

            {/* Soulful canine eyes */}
            {[46, 74].map((cx) => (
              <g key={cx}>
                <circle
                  cx={cx}
                  cy="54.5"
                  r="5.3"
                  fill="#5A3D29"
                  stroke={isVeryDark ? "#D7C6B0" : "#241B17"}
                  strokeWidth={isVeryDark ? "0.8" : "0.5"}
                  strokeOpacity={isVeryDark ? "0.55" : "0.35"}
                />
                <circle cx={cx} cy="54.7" r="3.6" fill="#1C1512" />
                <circle cx={cx - 1.4} cy="53" r="1.3" fill="#FFFDF8" />
                <circle cx={cx + 1.3} cy="56.3" r="0.55" fill="#FFFDF8" opacity="0.8" />
              </g>
            ))}

            {/* Glossy canine nose & breed-varied expression */}
            <path
              d="M53.2,63.2 C53.2,60 56.4,59 60,59 C63.6,59 66.8,60 66.8,63.2 C66.8,66.6 63.2,69 60,69 C56.8,69 53.2,66.6 53.2,63.2 Z"
              fill="#291F1B"
            />
            <ellipse cx="58.2" cy="61.4" rx="2.3" ry="0.95" fill="#FFFFFF" opacity="0.34" />
            {dogShowsTongue && (
              <path d="M56.6,75.2 Q60,81.4 63.4,75.2 Z" fill="#E38B85" />
            )}
            <path
              d={
                dogShowsTongue
                  ? "M60,68.9 L60,73.1 M51.5,73.3 Q55.8,77.3 60,73.3 Q64.2,77.3 68.5,73.3"
                  : "M60,68.9 L60,73.2 M52,73.6 Q56,77.4 60,73.6 Q64,77.4 68,73.6"
              }
              fill="none"
              stroke="#3B2E28"
              strokeWidth="1.55"
              strokeLinecap="round"
              strokeLinejoin="round"
            />
          </>
        )}

        {/* Warm gold rescue medallion centered on collar */}
        <circle cx="60" cy="96.5" r="4.3" fill="#E8BD68" stroke="#9A6C1A" strokeWidth="1" />
        <circle cx="58.9" cy="95.4" r="1.05" fill="#FFF8E3" opacity="0.88" />
      </g>
    </svg>
  );
};
