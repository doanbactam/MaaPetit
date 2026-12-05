import { useRef, useState } from 'react';
import { useTranslation } from 'react-i18next';
import { ArrowRight, Check, ShieldAlert, Sparkles } from 'lucide-react';
import clsx from 'clsx';
import { useAppStore } from '@/stores/appStore';
import { ModalPortal, useModalFocusTrap } from '@/components/ui/Modal';

/** Raise this and the copy in App.tsx when the notice changes materially. */
const SETUP_VERSION = 1;

const TASK_GROUPS = [
  {
    id: 'daily',
    titleKey: 'firstRun.groupDailyTitle',
    detailKey: 'firstRun.groupDailyDetail',
    tasks: ['daily_routine'],
  },
  {
    id: 'market',
    titleKey: 'firstRun.groupMarketTitle',
    detailKey: 'firstRun.groupMarketDetail',
    tasks: ['crop_market_check'],
  },
  {
    id: 'fishing',
    titleKey: 'firstRun.groupFishingTitle',
    detailKey: 'firstRun.groupFishingDetail',
    tasks: ['fishing_spot'],
  },
] as const;

function Toggle({ checked, onChange, title, detail }: {
  checked: boolean; onChange: (value: boolean) => void; title: string; detail?: string;
}) {
  return <label className={clsx('flex cursor-pointer items-start gap-3 rounded-lg border p-3 transition-colors',
    checked ? 'border-accent bg-accent/10' : 'border-border bg-bg-primary hover:bg-bg-hover')}>
    <input type="checkbox" checked={checked} onChange={(event) => onChange(event.target.checked)} className="mt-0.5 h-4 w-4 accent-[var(--color-accent)]" />
    <span className="min-w-0">
      <span className="block text-sm font-medium text-text-primary">{title}</span>
      {detail && <span className="mt-0.5 block text-xs leading-5 text-text-secondary">{detail}</span>}
    </span>
  </label>;
}

export function FirstRunSetup() {
  const { t } = useTranslation();
  const newUser = useAppStore((state) => !state.onboardingCompleted);
  const setSetupVersion = useAppStore((state) => state.setSetupVersion);
  const panelRef = useRef<HTMLDivElement>(null);
  const [step, setStep] = useState(0);
  const [accepted, setAccepted] = useState(false);
  const [groups, setGroups] = useState<Record<string, boolean>>({ daily: true, market: false, fishing: false });
  useModalFocusTrap({ containerRef: panelRef, onEscape: () => {} });

  const finish = () => {
    const state = useAppStore.getState();
    if (newUser) {
      const instance = state.instances.find((item) => item.id === state.activeInstanceId) ?? state.instances[0];
      for (const task of instance?.selectedTasks ?? []) {
        const group = TASK_GROUPS.find((item) => (item.tasks as readonly string[]).includes(task.taskName));
        if (group && task.enabled !== groups[group.id]) state.toggleTaskEnabled(instance.id, task.id);
      }
    }
    setSetupVersion(SETUP_VERSION);
  };

  const notice = <div className="space-y-3 text-sm leading-6 text-text-secondary">
    <div className="flex gap-2.5 rounded-lg border border-warning/30 bg-warning/5 p-3">
      <ShieldAlert className="mt-1 h-4 w-4 shrink-0 text-warning" />
      <p>{t('firstRun.disclaimerBody')}<strong className="font-medium text-text-primary">{t('firstRun.disclaimerRisk')}</strong></p>
    </div>
    <Toggle checked={accepted} onChange={setAccepted} title={t('firstRun.acceptNotice')} />
  </div>;

  const goals = <div className="space-y-2">
    <p className="text-sm text-text-secondary">{t('firstRun.goalsPrompt')}</p>
    {TASK_GROUPS.map((group) => <Toggle key={group.id} checked={groups[group.id]} title={t(group.titleKey)} detail={t(group.detailKey)}
      onChange={(value) => setGroups((current) => ({ ...current, [group.id]: value }))} />)}
  </div>;

  const preparation = <div className="space-y-3 text-sm leading-6 text-text-secondary">
    <p>{t('firstRun.preparePrompt')}</p>
    <ul className="space-y-2">
      {[t('firstRun.prepareItem1'),
        t('firstRun.prepareItem2'),
        t('firstRun.prepareItem3'),
        t('firstRun.prepareItem4'),
      ].map((item) => <li key={item} className="flex gap-2"><Check className="mt-1 h-4 w-4 shrink-0 text-accent" />{item}</li>)}
    </ul>
  </div>;

  const steps = newUser
    ? [{ title: t('firstRun.stepNotice'), body: notice }, { title: t('firstRun.stepGoals'), body: goals }, { title: t('firstRun.stepPrepare'), body: preparation }]
    : [{ title: t('firstRun.stepNotice'), body: notice }];
  const last = step === steps.length - 1;
  const blocked = step === 0 && !accepted;

  return <ModalPortal>
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/60 p-4">
      <div ref={panelRef} role="dialog" aria-modal="true" aria-labelledby="first-run-title"
        className="flex max-h-[85vh] w-full max-w-lg flex-col rounded-2xl bg-bg-secondary shadow-2xl">
        <div className="flex items-center gap-2 border-b border-border px-6 py-4">
          <Sparkles className="h-5 w-5 text-accent" />
          <h2 id="first-run-title" className="flex-1 text-lg font-semibold text-text-primary">{steps[step].title}</h2>
          {steps.length > 1 && <span className="text-xs tabular-nums text-text-muted">{step + 1} / {steps.length}</span>}
        </div>
        <div className="flex-1 overflow-y-auto px-6 py-4">{steps[step].body}</div>
        <div className="flex gap-2 border-t border-border px-6 py-4">
          {step > 0 && <button type="button" onClick={() => setStep(step - 1)}
            className="rounded-lg bg-bg-tertiary px-4 py-2.5 text-sm font-medium text-text-secondary hover:bg-bg-hover">{t('firstRun.prev')}</button>}
          <button type="button" disabled={blocked} onClick={() => last ? finish() : setStep(step + 1)}
            className="flex flex-1 items-center justify-center gap-1.5 rounded-lg bg-accent px-4 py-2.5 text-sm font-medium text-on-accent hover:bg-accent-hover disabled:cursor-not-allowed disabled:opacity-50">
            {last ? t('firstRun.start') : <>{t('firstRun.next')}<ArrowRight className="h-4 w-4" /></>}
          </button>
        </div>
      </div>
    </div>
  </ModalPortal>;
}
