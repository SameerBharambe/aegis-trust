import type { ReactNode } from "react";
import { Eyebrow } from "./ui";

export function PageHero({
  eyebrow,
  title,
  description,
  meta,
  children,
}: {
  eyebrow: string;
  title: string;
  description: string;
  meta?: ReactNode;
  children?: ReactNode;
}) {
  return (
    <section className="relative overflow-hidden border-b border-line">
      <div
        className="aegis-grid aegis-mask-fade pointer-events-none absolute inset-0 opacity-60"
        aria-hidden="true"
      />
      <div className="relative mx-auto w-full max-w-[1200px] px-4 pb-12 pt-12 sm:px-6 sm:pb-16 sm:pt-16 lg:px-8">
        <Eyebrow>{eyebrow}</Eyebrow>
        <div className="mt-5 grid gap-8 lg:grid-cols-[minmax(0,1.15fr)_minmax(0,0.85fr)] lg:items-end">
          <h1 className="max-w-3xl text-balance text-[34px] font-semibold leading-[1.04] tracking-ultra text-ink sm:text-[46px] lg:text-[52px]">
            {title}
          </h1>
          <div>
            <p className="max-w-xl text-pretty text-[14.5px] leading-[1.7] text-muted sm:text-[15px]">
              {description}
            </p>
            {meta ? <div className="mt-5 flex flex-wrap items-center gap-2">{meta}</div> : null}
          </div>
        </div>
        {children ? <div className="mt-8">{children}</div> : null}
      </div>
    </section>
  );
}
