// Переключатель «Простой / Профи» — в кабинете.
// Это вид интерфейса на этом устройстве — настройки бота он не меняет.

import { useStore } from "../store";
import { Seg } from "../components/controls";

export function UiSwitch() {
  const ui = useStore((s) => s.ui);
  const setUi = useStore((s) => s.setUi);
  return (
    <Seg
      className="uimode"
      value={ui}
      options={[
        ["simple", "Простой"],
        ["pro", "Профи"],
      ]}
      onChange={setUi}
      label="Режим интерфейса"
    />
  );
}
