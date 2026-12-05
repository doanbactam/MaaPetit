import { useTranslation } from 'react-i18next';
import { Keyboard, Play, StopCircle, AlertCircle, Globe, Sparkles } from 'lucide-react';
import { useAppStore } from '@/stores/appStore';
import { useShallow } from 'zustand/react/shallow';
import { SwitchButton, buildHotkeyCombo } from '@/components/FormControls';
import { DesktopOnlyWrapper } from '@/components/ui/DesktopOnlyWrapper';

const MOUSE_BUTTON_NAMES: Record<number, string> = {
  1: 'MouseMiddle',
  3: 'MouseX1',
  4: 'MouseX2',
};

export function HotkeySection() {
  const { t } = useTranslation();
  const { hotkeys, setHotkeys } = useAppStore(
    useShallow((state) => ({
      hotkeys: state.hotkeys,
      setHotkeys: state.setHotkeys,
    })),
  );
  const globalHotkeyError = useAppStore((state) => state.globalHotkeyError);
  const formatHotkeyDisplay = (value: string): string => {
    if (value === 'MouseMiddle') return t('mouseKey.middleFull');
    if (value === 'MouseX1') return t('mouseKey.x1Full');
    if (value === 'MouseX2') return t('mouseKey.x2Full');
    return value;
  };
  const toggleDialogueKey = hotkeys.toggleDialogue || 'F9';
  const hasConflict =
    hotkeys.startTasks === hotkeys.stopTasks ||
    toggleDialogueKey === hotkeys.startTasks ||
    toggleDialogueKey === hotkeys.stopTasks;

  const setCaptureGuard = (active: boolean) => {
    document.documentElement.dataset.maapetitKeyCapture = active ? 'active' : String(Date.now() + 300);
  };

  const handleMouseBind = (
    e: React.MouseEvent<HTMLInputElement>,
    field: 'startTasks' | 'stopTasks' | 'toggleDialogue',
  ) => {
    const mouseName = MOUSE_BUTTON_NAMES[e.button];
    if (!mouseName) return;
    e.preventDefault();
    e.stopPropagation();
    setCaptureGuard(false);
    setHotkeys({
      ...hotkeys,
      [field]: mouseName,
    });
  };

  return (
    <section id="section-hotkeys" className="space-y-4 scroll-mt-4">
      <h2 className="text-sm font-semibold text-text-primary uppercase tracking-wider flex items-center gap-2">
        <Keyboard className="w-4 h-4" />
        {t('settings.hotkeys')}
      </h2>

      <DesktopOnlyWrapper>
        <div className="bg-bg-secondary rounded-xl p-4 border border-border space-y-4">
          <p className="text-xs text-text-muted">
            {t('settings.hotkeysHint')}{t('residentAssist.hotkeyHintExtra')}
          </p>

          <div className="grid grid-cols-1 sm:grid-cols-3 gap-4">
            {/* 开始任务快捷键 */}
            <div className="space-y-2">
              <label className="flex items-center gap-2 text-xs font-medium text-text-secondary">
                <Play className="w-3 h-3 text-accent" />
                <span>{t('settings.hotkeysStartTasks')}</span>
              </label>
              <input
                type="text"
                readOnly
                value={formatHotkeyDisplay(hotkeys.startTasks)}
                placeholder="F10"
                onFocus={() => setCaptureGuard(true)}
                onBlur={() => setCaptureGuard(false)}
                onMouseDown={(e) => handleMouseBind(e, 'startTasks')}
                onAuxClick={(e) => e.preventDefault()}
                onKeyDown={(e) => {
                  e.preventDefault();
                  const combo = buildHotkeyCombo(e);
                  if (!combo) return;
                  setHotkeys({
                    ...hotkeys,
                    startTasks: combo,
                  });
                }}
                className="w-full px-3 py-2 rounded-lg bg-bg-tertiary border border-border text-sm text-text-primary focus:outline-none focus:ring-2 focus:ring-accent/50 cursor-pointer"
              />
            </div>

            {/* 结束任务快捷键 */}
            <div className="space-y-2">
              <label className="flex items-center gap-2 text-xs font-medium text-text-secondary">
                <StopCircle className="w-3 h-3 text-accent" />
                <span>{t('settings.hotkeysStopTasks')}</span>
              </label>
              <input
                type="text"
                readOnly
                value={formatHotkeyDisplay(hotkeys.stopTasks)}
                placeholder="F11"
                onFocus={() => setCaptureGuard(true)}
                onBlur={() => setCaptureGuard(false)}
                onMouseDown={(e) => handleMouseBind(e, 'stopTasks')}
                onAuxClick={(e) => e.preventDefault()}
                onKeyDown={(e) => {
                  e.preventDefault();
                  const combo = buildHotkeyCombo(e);
                  if (!combo) return;
                  setHotkeys({
                    ...hotkeys,
                    stopTasks: combo,
                  });
                }}
                className="w-full px-3 py-2 rounded-lg bg-bg-tertiary border border-border text-sm text-text-primary focus:outline-none focus:ring-2 focus:ring-accent/50 cursor-pointer"
              />
            </div>

            {/* 开关常驻辅助快捷键 */}
            <div className="space-y-2">
              <label className="flex items-center gap-2 text-xs font-medium text-text-secondary">
                <Sparkles className="w-3 h-3 text-accent" />
                <span>{t('residentAssist.hotkeyToggleLabel')}</span>
              </label>
              <input
                type="text"
                readOnly
                value={formatHotkeyDisplay(toggleDialogueKey)}
                placeholder="F9"
                onFocus={() => setCaptureGuard(true)}
                onBlur={() => setCaptureGuard(false)}
                onMouseDown={(e) => handleMouseBind(e, 'toggleDialogue')}
                onAuxClick={(e) => e.preventDefault()}
                onKeyDown={(e) => {
                  e.preventDefault();
                  const combo = buildHotkeyCombo(e);
                  if (!combo) return;
                  setHotkeys({
                    ...hotkeys,
                    toggleDialogue: combo,
                  });
                }}
                className="w-full px-3 py-2 rounded-lg bg-bg-tertiary border border-border text-sm text-text-primary focus:outline-none focus:ring-2 focus:ring-accent/50 cursor-pointer"
              />
            </div>
          </div>

          {hasConflict && (
            <div className="flex items-center gap-2 text-xs text-warning">
              <AlertCircle className="w-3 h-3" />
              <span>
                {t('settings.hotkeysConflict')}
                {hotkeys.globalEnabled && ` (${t('settings.hotkeysGlobalOnlyStart')})`}
              </span>
            </div>
          )}

          {/* 全局快捷键注册失败提示 */}
          {globalHotkeyError && (
            <div className="flex items-start gap-2 px-2.5 py-1.5 rounded-lg bg-error/10 text-error text-xs">
              <AlertCircle className="w-3.5 h-3.5 flex-shrink-0 mt-0.5" />
              <span>
                {globalHotkeyError.conflict
                  ? t('settings.hotkeysGlobalConflict', { combo: globalHotkeyError.combo })
                  : t('settings.hotkeysGlobalRegisterFailed', {
                      combo: globalHotkeyError.combo,
                      error: globalHotkeyError.message,
                    })}
              </span>
            </div>
          )}

          {/* 全局快捷键开关 */}
          <div className="flex items-center justify-between pt-4 border-t border-border">
            <div className="flex items-center gap-3">
              <Globe className="w-5 h-5 text-accent" />
              <div>
                <span className="font-medium text-text-primary">{t('settings.hotkeysGlobal')}</span>
                <p className="text-xs text-text-muted mt-0.5">{t('settings.hotkeysGlobalHint')}</p>
              </div>
            </div>
            <SwitchButton
              value={hotkeys.globalEnabled ?? false}
              onChange={(v) => setHotkeys({ ...hotkeys, globalEnabled: v })}
            />
          </div>
        </div>
      </DesktopOnlyWrapper>
    </section>
  );
}
