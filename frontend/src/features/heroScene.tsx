// Живой фон шапки «Обучения»: у каждого профиля монет своя сцена.
// Блючипы — гравюра с банкноты и цепь блоков; альткоины — планета, орбиты и ракета; мемкоины — пёс, лягушка и свечи вверх.

import { CurrencyBtc, Rocket } from "@phosphor-icons/react";
import type { CSSProperties, ReactNode } from "react";

/** Гильош — узор защиты с банкнот: волна, обёрнутая вокруг круга. */
const rosette = (r: number, amp: number, waves: number, shift = 0) =>
  Array.from({ length: 181 }, (_, i) => {
    const t = (i / 180) * 2 * Math.PI;
    const q = r + amp * Math.cos(waves * t + shift);
    return `${i ? "L" : "M"}${(q * Math.cos(t)).toFixed(1)} ${(q * Math.sin(t)).toFixed(1)}`;
  }).join("") + "Z";

const RINGS = [0, 1, 2, 3, 4, 5].map((i) => rosette(88, 15, 12, (i * Math.PI) / 3));
const INNER = [0, 1, 2].map((i) => rosette(49, 6, 18, (i * 2 * Math.PI) / 3));

const Block = ({ x, y, i }: { x: number; y: number; i: number }) => (
  <g transform={`translate(${x} ${y})`}>
    <g className="hs-block" style={{ "--i": i } as CSSProperties}>
      <path d="M0-19 17-9.5 0 0-17-9.5Z" opacity=".5" />
      <path d="M-17-9.5 0 0V19L-17 9.5Z" opacity=".28" />
      <path d="M17-9.5 0 0V19L17 9.5Z" opacity=".14" />
      <path className="hs-line" d="M0-19 17-9.5V9.5L0 19-17 9.5V-9.5ZM-17-9.5 0 0 17-9.5M0 0V19" />
    </g>
  </g>
);

function Bluechip() {
  return (
    <>
      <path className="hs-line hs-link" d="M216 50H372" />
      {[216, 274, 332].map((x, i) => (
        <Block key={x} x={x} y={50} i={i} />
      ))}
      <g transform="translate(460 92)">
        <g className="hs-turn hs-line thin">
          {RINGS.map((d) => (
            <path key={d} d={d} />
          ))}
        </g>
        <circle r="66" className="hs-coin" />
        <circle r="62" className="hs-line" strokeDasharray="1.5 3" strokeWidth="5" />
        <g className="hs-turn back hs-line thin">
          {INNER.map((d) => (
            <path key={d} d={d} />
          ))}
        </g>
        <circle r="40" className="hs-coin" />
        <CurrencyBtc x={-31} y={-31} width={62} height={62} weight="bold" />
      </g>
    </>
  );
}

const ellipse = (rx: number, ry: number) => `M${-rx} 0A${rx} ${ry} 0 1 0 ${rx} 0A${rx} ${ry} 0 1 0 ${-rx} 0Z`;
const ORBITS = [ellipse(96, 24), ellipse(158, 46)];
/** Альткоины на орбитах: знак, орбита, место на ней (%), секунды на круг. */
const ALTS: { o: number; at: number; s: number; c: string; d: string }[] = [
  { o: 0, at: 18, s: 22, c: "#E8596A", d: "M0-5.5 5.5 4.5H-5.5Z" },
  { o: 0, at: 66, s: 22, c: "#5B8DEF", d: "M0-5.5 4.8-2.7V2.7L0 5.5-4.8 2.7V-2.7Z" },
  { o: 1, at: 8, s: 38, c: "#4CC9F0", d: "M0-6C3-2 4.5 0 4.5 2A4.5 4.5 0 0 1-4.5 2C-4.5 0-3-2 0-6Z" },
  { o: 1, at: 41, s: 38, c: "#E0B341", d: "M-5-5H5V-1.5H-5ZM-5 1.5H5V5H-5Z" },
  { o: 1, at: 74, s: 38, c: "#C77DFF", d: "M0-6 1.8-1.8 6 0 1.8 1.8 0 6-1.8 1.8-6 0-1.8-1.8Z" },
];
const STARS = [[262, 30], [318, 148], [346, 62], [392, 22], [420, 160], [556, 24], [572, 166], [618, 18], [702, 60], [706, 150], [290, 92], [640, 172]];

const Alts = () => (
  <>
    {ALTS.map((a) => (
      <g key={a.at} className="hs-orb" style={{ offsetPath: `path("${ORBITS[a.o]}")`, "--at": `${a.at}%`, "--s": `${a.s}s` } as CSSProperties}>
        <circle r="11" fill={a.c} />
        <circle r="8.5" fill="none" stroke="#fff" strokeOpacity=".45" />
        <path d={a.d} fill="#fff" />
      </g>
    ))}
  </>
);

function Altcoin() {
  return (
    <>
      <defs>
        <radialGradient id="hs-planet" cx=".32" cy=".28" r=".85">
          <stop offset="0" stopColor="#CFC7FF" />
          <stop offset=".45" stopColor="#8B7CF6" />
          <stop offset="1" stopColor="#231C52" />
        </radialGradient>
        <clipPath id="hs-disc">
          <circle r="46" />
        </clipPath>
        {/* Ближняя к зрителю половина орбит: монеты здесь проходят перед планетой. */}
        <clipPath id="hs-near">
          <rect x="-200" y="0" width="400" height="90" />
        </clipPath>
      </defs>
      {STARS.map(([x, y], i) => (
        <circle key={x} className="hs-star" cx={x} cy={y} r={i % 3 ? 1.1 : 1.9} style={{ "--i": i } as CSSProperties} />
      ))}
      <g transform="translate(462 94) rotate(-14)">
        {ORBITS.map((d) => (
          <path key={d} d={d} className="hs-line" opacity=".55" />
        ))}
        <Alts />
        <circle r="46" fill="url(#hs-planet)" />
        <g clipPath="url(#hs-disc)" fill="none" stroke="#fff" strokeLinecap="round" opacity=".2">
          <path d="M-50-18Q0-6 50-20" strokeWidth="5" />
          <path d="M-50 4Q0 18 50 2" strokeWidth="9" />
          <path d="M-40 26Q0 38 44 24" strokeWidth="4" />
        </g>
        <g clipPath="url(#hs-near)">
          {ORBITS.map((d) => (
            <path key={d} d={d} className="hs-line" />
          ))}
          <Alts />
        </g>
      </g>
      <g className="hs-rocket">
        <path d="M-74 0H-16M-58-5H-20M-50 5H-20" className="hs-line" strokeLinecap="round" />
        {/* Ракета Phosphor смотрит вверх; путь ведёт её носом вперёд. */}
        <g transform="rotate(90)">
          <Rocket x={-15} y={-15} width={30} height={30} weight="fill" color="#EDEAFF" />
        </g>
      </g>
    </>
  );
}

/** Свечи «памп»: чем правее, тем круче; пара красных — для честности. */
const CANDLES = Array.from({ length: 17 }, (_, i) => {
  const up = i % 5 !== 3;
  const h = 10 + i * 1.6 + (i % 3) * 6;
  return { x: 340 + i * 23, y: 158 - (i / 16) ** 2 * 128 - h / 2, h, up };
});

function Meme() {
  return (
    <>
      {CANDLES.map((c, i) => (
        <g key={c.x} className="hs-candle" style={{ "--i": i } as CSSProperties} fill={c.up ? "var(--c-up)" : "var(--c-down)"}>
          <rect x={c.x - 5} y={c.y} width="10" height={c.h} rx="2" />
          <rect x={c.x - 0.75} y={c.y - 8} width="1.5" height={c.h + 16} />
        </g>
      ))}
      <g transform="translate(388 168)">
        <g className="hs-frog">
          <path d="M-46 12C-50-18-30-30 0-30S50-18 46 12Z" fill="#6DAF4A" />
          {[-19, 19].map((x) => (
            <g key={x} transform={`translate(${x} -30)`}>
              <circle r="15" fill="#6DAF4A" />
              <circle r="10.5" fill="#F4F6EE" />
              <circle cx="3" cy="1" r="5" fill="#15181C" />
              <path className="hs-lid" d="M-11 0A11 11 0 0 1 11 0Z" fill="#5A9A3A" />
            </g>
          ))}
          <path d="M-30-8Q0 6 30-8" fill="none" stroke="#B5573F" strokeWidth="5" strokeLinecap="round" />
        </g>
      </g>
      <g transform="translate(492 88)">
        <g className="hs-doge">
          <circle r="55" fill="#B97A1E" />
          <circle r="50" fill="#E7B23F" />
          <circle r="46" fill="none" stroke="#FFE7A3" strokeDasharray="2 4" strokeWidth="2" />
          <path d="M-36-10-35-50-9-34ZM36-10 35-50 9-34Z" fill="#C9812F" />
          <path d="M-31-20-30-40-17-32ZM31-20 30-40 17-32Z" fill="#F6D9B0" />
          <path d="M-37-4C-38-32-16-37 0-37S38-32 37-4C40 18 24 39 0 39S-40 18-37-4Z" fill="#DE9A43" />
          <path d="M-36 6C-30-4-17-3-12 6-9-5 9-5 12 6 17-3 30-4 36 6 35 26 21 38 0 38S-35 26-36 6Z" fill="#FFF3DF" />
          <path d="M-20-17Q-14-22-9-17M20-17Q14-22 9-17" fill="none" stroke="#FFF3DF" strokeWidth="5" strokeLinecap="round" />
          <g fill="#1B1410">
            <ellipse cx="-15" cy="-4" rx="5" ry="5.5" />
            <ellipse className="hs-wink" cx="15" cy="-4" rx="5" ry="5.5" />
            <ellipse cx="0" cy="11" rx="6.5" ry="4.5" />
          </g>
          <circle cx="-13" cy="-6" r="1.7" fill="#fff" />
          <path d="M-5 21Q0 34 5 21Z" fill="#F0717C" />
          <path d="M0 15V19M-13 18Q-7 25 0 19 7 25 13 18" fill="none" stroke="#1B1410" strokeWidth="2.2" strokeLinecap="round" />
        </g>
      </g>
      <g className="hs-wow">
        <text x="388" y="42" fill="#FF6B9A" style={{ "--i": 0 } as CSSProperties}>wow</text>
        <text x="556" y="26" fill="#57D2FF" style={{ "--i": 1 } as CSSProperties}>such pump</text>
        <text x="534" y="168" fill="#FFD84B" style={{ "--i": 2 } as CSSProperties}>very risk</text>
      </g>
    </>
  );
}

const SCENES: [string, ReactNode][] = [
  ["bluechip", <Bluechip key="b" />],
  ["altcoin", <Altcoin key="a" />],
  ["meme", <Meme key="m" />],
];

/** Сцены лежат стопкой: при смене профиля одна растворяется в другой, скрытые стоят на паузе. */
export function HeroScene({ profile }: { profile?: string }) {
  return (
    <div className="hs" aria-hidden="true">
      {SCENES.map(([id, art]) => (
        <div key={id} className={`hs-s ${id}`} data-on={id === profile}>
          <svg viewBox="0 8 720 168">
            {art}
          </svg>
        </div>
      ))}
    </div>
  );
}
