import { useEffect, useLayoutEffect, useRef, useState, type CSSProperties, type ReactNode } from "react";
import { createPortal } from "react-dom";
import { ChevronDown } from "lucide-react";

/**
 * A button that opens a small floating panel. The panel is positioned with
 * `position: fixed` so it escapes scrolling and clipped containers, and it
 * closes on outside click, Escape, scroll or resize.
 */
export function Popover({
  label,
  icon,
  title,
  align = "end",
  className = "",
  buttonClass = "",
  disabled,
  caret = true,
  children,
}: {
  label?: ReactNode;
  icon?: ReactNode;
  title?: string;
  align?: "start" | "end";
  className?: string;
  buttonClass?: string;
  disabled?: boolean;
  caret?: boolean;
  children: ReactNode | ((close: () => void) => ReactNode);
}) {
  const [open, setOpen] = useState(false);
  const [style, setStyle] = useState<CSSProperties>({});
  const root = useRef<HTMLDivElement>(null);
  const trigger = useRef<HTMLButtonElement>(null);
  const panel = useRef<HTMLDivElement>(null);
  const close = () => setOpen(false);

  useLayoutEffect(() => {
    if (!open || !trigger.current) return;
    const r = trigger.current.getBoundingClientRect();
    const below = window.innerHeight - r.bottom;
    const up = below < 260 && r.top > below;
    setStyle({
      position: "fixed",
      ...(up ? { bottom: window.innerHeight - r.top + 6 } : { top: r.bottom + 6 }),
      ...(align === "end" ? { right: Math.max(8, window.innerWidth - r.right) } : { left: Math.max(8, r.left) }),
      maxHeight: `${Math.max(160, (up ? r.top : below) - 18)}px`,
    });
  }, [open, align]);

  useEffect(() => {
    if (!open) return;
    const outside = (e: PointerEvent) => {
      const target = e.target as Node;
      if (!root.current?.contains(target) && !panel.current?.contains(target)) setOpen(false);
    };
    const dismiss = (e: Event) => {
      if (panel.current && e.target instanceof Node && panel.current.contains(e.target)) return;
      setOpen(false);
    };
    document.addEventListener("pointerdown", outside);
    window.addEventListener("resize", dismiss);
    window.addEventListener("scroll", dismiss, true);
    requestAnimationFrame(() => panel.current?.querySelector<HTMLElement>("[data-autofocus]")?.focus());
    return () => {
      document.removeEventListener("pointerdown", outside);
      window.removeEventListener("resize", dismiss);
      window.removeEventListener("scroll", dismiss, true);
    };
  }, [open]);

  return (
    <div
      ref={root}
      className={`popover ${className}`}
      onKeyDown={(e) => {
        if (e.key === "Escape" && open) {
          e.stopPropagation();
          setOpen(false);
          trigger.current?.focus();
        }
      }}
    >
      <button
        ref={trigger}
        type="button"
        className={`${buttonClass} ${open ? "is-open" : ""}`}
        aria-expanded={open}
        aria-haspopup="true"
        title={title}
        disabled={disabled}
        onClick={() => setOpen(!open)}
      >
        {icon}
        {label}
        {caret && <ChevronDown size={13} className="caret" aria-hidden="true" />}
      </button>
      {open &&
        createPortal(
          <div
            ref={panel}
            className="popover-panel"
            style={style}
            role="group"
            aria-label={typeof label === "string" ? label : title}
          >
            {typeof children === "function" ? children(close) : children}
          </div>,
          document.body,
        )}
    </div>
  );
}
