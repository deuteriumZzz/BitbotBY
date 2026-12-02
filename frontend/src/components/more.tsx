// Вложенная плашка «ещё настройки»: вся шапка — кнопка со стрелкой, содержимое плавно раскрывается внутри той же рамки.

import { CaretDown } from "@phosphor-icons/react";
import type { ReactNode } from "react";

export function More(props: { icon: ReactNode; title: string; sub: ReactNode; open: boolean; onToggle: () => void; children: ReactNode }) {
  return (
    <div className="more" data-open={props.open}>
      <button type="button" className="more-h" aria-expanded={props.open} onClick={props.onToggle}>
        <span className="more-ico" aria-hidden="true">
          {props.icon}
        </span>
        <span className="more-t">
          <b>{props.title}</b>
          <small>{props.sub}</small>
        </span>
        <CaretDown className="more-c" weight="bold" aria-hidden="true" />
      </button>
      <div className="fold" data-open={props.open}>
        <div>
          <div className="more-b">{props.children}</div>
        </div>
      </div>
    </div>
  );
}
