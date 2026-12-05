import { useTranslation } from 'react-i18next';
import { AlertTriangle, Download, FolderOpen, PackageX } from 'lucide-react';
import { exit } from '@tauri-apps/plugin-process';

export type BadPathType = 'root' | 'temp' | 'patch' | 'incomplete';

const RELEASES_URL = 'https://github.com/architect9331/MaaPetit/releases';

interface BadPathModalProps {
  show: boolean;
  type: BadPathType;
}

export function BadPathModal({ show, type }: BadPathModalProps) {
  const { t } = useTranslation();

  const handleExit = async () => {
    await exit(0);
  };

  const handleOpenReleases = () => {
    void import('@tauri-apps/plugin-opener')
      .then(({ openUrl }) => openUrl(RELEASES_URL))
      .catch(() => {
        window.open(RELEASES_URL, '_blank', 'noopener,noreferrer');
      });
  };

  if (!show) return null;

  const isPackageIssue = type === 'patch' || type === 'incomplete';

  const headerTitle =
    type === 'patch'
      ? t('badPath.patchHeader', '下载成了增量更新包')
      : type === 'incomplete'
        ? t('badPath.incompleteHeader', '运行文件不完整')
        : t('badPath.title', '程序位置不对');

  const mainTitle =
    type === 'root'
      ? t('badPath.rootTitle', '别把程序放在磁盘根目录啦！')
      : type === 'temp'
        ? t('badPath.tempTitle', '你好像直接双击压缩包里的程序了')
        : type === 'patch'
          ? t('badPath.patchTitle', '当前目录是增量更新包，无法直接运行')
          : t('badPath.incompleteTitle', '缺少核心框架或运行环境文件');

  const mainDescription =
    type === 'root'
      ? t(
          'badPath.rootDescription',
          '程序放在 C盘、D盘 这种根目录下会出问题的。找个文件夹放进去再用吧，比如「D:\\我的软件\\」之类的。',
        )
      : type === 'temp'
        ? t(
            'badPath.tempDescription',
            '程序现在在临时目录里跑着呢，一关掉可能就没了。先把压缩包解压到一个文件夹里，再打开里面的程序吧。',
          )
        : type === 'patch'
          ? t(
              'badPath.patchDescription',
              '增量包（.patch.zip）只包含版本差异文件，缺少核心框架和 Python 运行环境，直接解压会出现无法连接游戏窗口等问题。请重新下载完整包并完整解压后再运行。',
            )
          : t(
              'badPath.incompleteDescription',
              '未在程序目录找到完整的核心框架（maafw）或内置 Python 运行环境，可能是只解压了一部分、单独拖出了主程序，或被安全软件误删隔离。请重新下载完整包解压到独立文件夹。',
            );

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/60 animate-in fade-in duration-200">
      <div className="mxu-overlay-surface w-full max-w-md mx-4 bg-bg-secondary rounded-xl shadow-2xl border border-border overflow-hidden animate-in zoom-in-95 duration-200">
        {/* 标题栏 */}
        <div className="flex items-center px-4 py-3 bg-bg-tertiary border-b border-border">
          <div className="flex items-center gap-2">
            <AlertTriangle className="w-5 h-5 text-warning" />
            <span className="text-sm font-medium text-text-primary">{headerTitle}</span>
          </div>
        </div>

        {/* 内容区 */}
        <div className="p-5 space-y-4">
          {/* 图标和主要提示 */}
          <div className="flex flex-col items-center text-center space-y-3">
            <div className="w-16 h-16 rounded-full bg-warning/10 flex items-center justify-center">
              {isPackageIssue ? (
                <PackageX className="w-8 h-8 text-warning" />
              ) : (
                <FolderOpen className="w-8 h-8 text-warning" />
              )}
            </div>
            <div className="space-y-2">
              <p className="text-text-primary font-medium">{mainTitle}</p>
              <p className="text-sm text-text-secondary leading-relaxed">{mainDescription}</p>
            </div>
          </div>

          {/* 提示区 */}
          {isPackageIssue ? (
            <div className="p-3 bg-bg-tertiary rounded-lg space-y-1.5 text-xs">
              <p className="font-medium text-text-primary">
                {t('badPath.packageGuideTitle', '请认准正确的文件名：')}
              </p>
              <p className="text-text-secondary">
                {t('badPath.packageFullLine', '✅ 完整包：MaaPetit-vX.X.X-win-x86_64.zip（首次或重装请下这个）')}
              </p>
              <p className="text-text-muted">
                {t('badPath.packagePatchLine', '❌ 增量包：*-from-v*.patch.zip（仅供软件内自动更新，无需手动下载）')}
              </p>
            </div>
          ) : (
            <div className="p-3 bg-bg-tertiary rounded-lg">
              <p className="text-xs text-text-muted">
                {t(
                  'badPath.hint',
                  '小提示：建议解压到一个专门的文件夹，比如「D:\\MaaXXX」，别放桌面或者下载文件夹，那样更方便管理。',
                )}
              </p>
            </div>
          )}
        </div>

        {/* 底部按钮 */}
        <div className="flex items-center justify-end gap-2 px-4 py-3 bg-bg-tertiary border-t border-border">
          {isPackageIssue && (
            <button
              onClick={handleOpenReleases}
              className="inline-flex items-center gap-1.5 px-4 py-2 text-sm bg-accent text-on-accent hover:bg-accent-hover rounded-lg transition-colors"
            >
              <Download className="w-4 h-4" />
              {t('badPath.downloadFull', '前往下载完整包')}
            </button>
          )}
          <button
            onClick={handleExit}
            className={
              isPackageIssue
                ? 'px-4 py-2 text-sm bg-bg-secondary text-text-primary border border-border hover:bg-bg-hover rounded-lg transition-colors'
                : 'px-4 py-2 text-sm bg-accent text-on-accent hover:bg-accent-hover rounded-lg transition-colors'
            }
          >
            {t('badPath.exit', '退出程序')}
          </button>
        </div>
      </div>
    </div>
  );
}
