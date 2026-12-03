// Живая сценка у кнопки запуска: какие монеты торгует бот и какой сейчас сезон рынка.
// Блючипы — крутится монета, альткоины — взлетает ракета, мемкоины — бежит пёс. Бот на паузе — сценка замирает.

import { ArrowsClockwise, Warning } from "@phosphor-icons/react";

import type { Season } from "../lib/types";
import { useStore } from "../store";
import { cfg, profileName } from "./bots";
import { SEASON_NAME } from "./market";

/** Блючипы: монета ₿ крутится, за ней едет цепь блоков. */
const Coin = () => (
  <>
    <g className="pt-chain" fill="none" stroke="#F7931A" strokeWidth="1.4" strokeLinejoin="round">
      <path d="M-20 38H240" strokeDasharray="3 4" opacity=".6" />
      {[0, 45, 90, 135, 180, 225].map((x) => (
        <path key={x} d={`M${x} 27l10 5.5v11l-10 5.5-10-5.5v-11zM${x - 10} 32.5l10 5.5 10-5.5M${x} 38v11`} fill="#2A1D0C" />
      ))}
    </g>
    <g transform="translate(90 38)">
      <circle className="pt-halo" r="31" fill="none" stroke="#F7931A" strokeWidth="1.2" strokeDasharray="2 5" />
      <rect x="-3" y="-25" width="6" height="50" rx="2.5" fill="#9A560A" />
      <g className="pt-coin">
        <circle r="25" fill="#C9700C" />
        <circle r="22" fill="#F7931A" />
        <circle r="18.5" fill="none" stroke="#FFD08A" strokeWidth="1.2" strokeDasharray="1.5 2.5" />
        <path d="M-6-10.500H2A5 5 0 0 1 2-.5H-6M2-.5H3.500A5.5 5.5 0 0 1 3.5 10.500H-6V-10.500M-9-10.500H-6M-9 10.500H-6M-3-14V-10.500M2-14V-10.500M-3 10.500V14M2 10.500V14" fill="none" stroke="#fff" strokeWidth="3" strokeLinecap="round" strokeLinejoin="round" />
      </g>
    </g>
  </>
);

const SKY = [[14, 8], [33, 44], [52, 22], [66, 62], [118, 14], [130, 50], [149, 30], [166, 64], [44, 70], [108, 40]];

/** Альткоины: ракета прилетает снизу, набирает ход и уходит вверх; на паузе стоит на планете. */
const Liftoff = () => (
  <>
    {/* Небо нарисовано дважды и едет вниз на свою высоту — шва не видно. */}
    <g className="pt-sky" stroke="#CFC7FF" strokeLinecap="round">
      {[0, -76].map((dy) =>
        SKY.map(([x, y], i) => <path key={`${dy}:${x}`} d={`M${x} ${y + dy}v${i % 3 ? 3 : 9}`} strokeWidth={i % 3 ? 1.6 : 1.2} opacity={i % 2 ? 0.5 : 0.9} />),
      )}
    </g>
    <g className="pt-planet">
      <ellipse cx="90" cy="98" rx="96" ry="36" fill="#5B4CC4" />
      <path d="M20 78Q50 70 74 74M104 80Q130 72 152 80" fill="none" stroke="#8B7CF6" strokeWidth="4" strokeLinecap="round" />
    </g>
    <g className="pt-rocket">
      <g className="pt-shake">
        <path className="pt-flame" d="M83 55Q90 84 97 55Z" fill="#FF9D3D" />
        <path className="pt-flame in" d="M86.5 55Q90 72 93.5 55Z" fill="#FFE9A8" />
        <path d="M80 38C70 43 69 52 71 60L81 53ZM100 38C110 43 111 52 109 60L99 53Z" fill="#6A5AE0" />
        <path d="M90 6C100 15 103 27 102 38L98 56H82L78 38C77 27 80 15 90 6Z" fill="#EDEAFF" />
        <path d="M90 6C95 10.5 98.5 16 100.5 22H79.500C81.5 16 85 10.5 90 6Z" fill="#8B7CF6" />
        <circle cx="90" cy="32" r="6" fill="#231C52" stroke="#8B7CF6" strokeWidth="2.2" />
        <path d="M87 30Q88 28 90.5 28" fill="none" stroke="#fff" strokeWidth="1.4" strokeLinecap="round" />
        <path d="M82 56H98L96 60H84Z" fill="#4A3DB0" />
      </g>
    </g>
  </>
);

/** Мемкоины: пёс бежит за монетой мимо растущих свечей; на паузе лежит и спит. */
const Run = () => (
  <>
    <g className="pt-back" fill="#4BE08A" opacity=".32">
      {[0, 180].map((dx) =>
        [[8, 34, 14], [30, 28, 18], [52, 32, 12], [74, 20, 20], [96, 24, 14], [118, 12, 22], [140, 18, 16], [162, 26, 16]].map(([x, y, h]) => (
          <path key={dx + x} d={`M${x + dx} ${y}h7v${h}h-7zM${x + dx + 3} ${y - 4}h1v${h + 8}h-1z`} />
        )),
      )}
    </g>
    <path className="pt-road" d="M-20 66H220" stroke="#FF6B3D" strokeWidth="2" strokeLinecap="round" strokeDasharray="16 9 4 11" />
    <g className="pt-prey">
      <circle cx="158" cy="54" r="8.5" fill="#E7B23F" stroke="#B97A1E" strokeWidth="2" />
      <path d="M155 50V58M155 50H157A4 4 0 0 1 157 58H155M153 54H158" fill="none" stroke="#7A4C0C" strokeWidth="1.5" strokeLinecap="round" />
    </g>
    <g className="pt-dog" strokeLinecap="round" strokeLinejoin="round">
      <g fill="none" stroke="#A8661F" strokeWidth="6">
        <path className="pt-leg hind far" d="M68 46L65 55 68 63" />
        <path className="pt-leg fore far" d="M102 46L102 55 103 63" />
      </g>
      <path className="pt-tail" d="M60 37C48 36 45 23 54 20 62 18 64 27 58 28" fill="none" stroke="#DE9A43" strokeWidth="7" />
      <path d="M55 40C54 29 66 28 78 30 90 31 99 26 107 29 114 36 111 47 101 51 88 54 78 49 69 53 60 54 55 48 55 40Z" fill="#DE9A43" />
      <path d="M70 52.500C78 49 88 54 101 51 107 49 110 44 111 39 102 47 84 45 70 52.500Z" fill="#FFF3DF" />
      <g fill="none" stroke="#DE9A43" strokeWidth="6.5">
        <path className="pt-leg hind" d="M63 46L59 55 62 63" />
        <path className="pt-leg fore" d="M105 46L105 55 106 63" />
      </g>
      <g className="pt-head">
        <path d="M105 20 103 5 113 13ZM116 13 121 3 125 16Z" fill="#C9812F" />
        <path d="M102 26C102 16 110 11 117 12 126 13 129 20 129 25 133 26 137 28 136 32 134 37 126 40 117 40 107 40 102 34 102 26Z" fill="#DE9A43" />
        <path d="M136 31C134 37 126 40 117 40 111 40 107 37 105 34 112 35 117 32 120 28 125 26 133 27 136 31Z" fill="#FFF3DF" />
        <ellipse className="pt-eye" cx="120" cy="22" rx="2.3" ry="2.7" fill="#1B1410" />
        <ellipse cx="135" cy="28.5" rx="2.8" ry="2.2" fill="#1B1410" />
        <path className="pt-tongue" d="M124 37C120 39 117 44 113 43 112 39 118 36 122 35Z" fill="#F0717C" />
        <path d="M133 33Q128 37 122 35" fill="none" stroke="#1B1410" strokeWidth="1.5" />
        <path d="M103 35Q108 41 114 41" fill="none" stroke="#E2464B" strokeWidth="3.5" />
      </g>
    </g>
  </>
);

const PETS: Record<string, () => JSX.Element> = { bluechip: Coin, altcoin: Liftoff, meme: Run };
/** Кто сильнее в этот сезон — для подсказки. */
const LEADS: Record<string, string> = { bluechip: "сильнее держится BTC", altcoin: "альткоины растут быстрее BTC", meme: "ажиотаж вокруг мемов" };

export function petState(p: { profile: string; season: Season | null; auto: boolean; paused: boolean }): { miss: boolean; season: string; tip: string } {
  const sig = p.season?.signal ?? null;
  const miss = sig !== null && sig !== p.profile;
  const season = !p.season ? "Сезон узнаём" : sig ? SEASON_NAME[sig] : "Сезона нет";
  const tip = [
    `${p.paused ? "Бот на паузе, выбраны" : "Бот торгует:"} ${profileName(p.profile).toLowerCase()}.`,
    !p.season ? "Сезон рынка бот ещё не проверил." : !sig ? "Явного сезона на рынке сейчас нет." : `На рынке ${season.toLowerCase().replace("btc", "BTC")}: ${LEADS[sig]}.`,
    miss && (p.auto ? "Бот сменит профиль сам, когда сезон подтвердится." : "Профиль не по сезону, и менять его сам бот не будет: так настроено."),
    "Нажмите, чтобы открыть выбор профиля.",
  ];
  return { miss, season, tip: tip.filter(Boolean).join(" ") };
}

export function SeasonPet({ className }: { className: string }) {
  const profile = useStore((s) => s.bot?.profile ?? null);
  const paused = useStore((s) => s.bot?.paused ?? false);
  const alive = useStore((s) => s.alive);
  const season = useStore((s) => s.market?.season ?? null);
  const auto = useStore((s) => cfg<string>(s.config, "SEASON_SWITCH_MODE", "alert") === "auto");
  const Art = profile ? PETS[profile] : undefined;
  if (!profile || !Art) return null;
  const st = petState({ profile, season, auto, paused });
  const open = () => {
    const s = useStore.getState();
    if (s.ui === "simple") s.setTab("bots");
    else s.openNode("scan");
  };
  return (
    <button type="button" className={`pet ${className}`} data-still={paused || !alive} title={alive ? st.tip : "Бот не отвечает. Показаны последние известные профиль и сезон."} onClick={open}>
      <span className={`pet-a ${profile}`} aria-hidden="true">
        <svg key={profile} viewBox="0 0 180 76" preserveAspectRatio="xMidYMid slice">
          <Art />
        </svg>
      </span>
      <span className="pet-t">
        <b>
          {profileName(profile)}
          {auto && <ArrowsClockwise weight="bold" role="img" aria-label="меняется сам по сезону" />}
        </b>
        <small className={st.miss ? "miss" : ""}>
          {st.miss && <Warning weight="fill" role="img" aria-label="не по сезону" />}
          {st.season}
        </small>
      </span>
    </button>
  );
}
