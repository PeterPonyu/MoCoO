/**
 * Texts of the earlier MoCoO page.
 */
export const SITE = {
  slug: 'MoCoO',
  navTitle: 'MoCoO',
  title: 'MoCoO — PyTorch count VAE package',
  kicker: 'Package mocoo',
  lead:
    'Installable PyTorch package: a count VAE with optional Momentum Contrast and optional Neural ODE heads for single-cell embeddings.',
  physicalObject:
    'The mocoo package (PyPI and GitHub).',
  primaryClaim:
    'Package index.',
  homepage: 'https://peterponyu.github.io/',
  scportal: 'https://peterponyu.github.io/scportal/',
  github: 'https://github.com/PeterPonyu/MoCoO',
  pypi: 'https://pypi.org/project/mocoo/',
  packageName: 'mocoo',
  packageVersion: '0.0.3',
  binding: 'mocoo-pypi-index',
} as const;

export type BadgeConfig = {
  label: string;
  href?: string;
  enabled: boolean;
  disabledReason?: string;
};

export const BADGES = {
  code: {
    label: 'Code',
    href: SITE.github,
    enabled: true,
  } satisfies BadgeConfig,
  site: {
    label: 'Index',
    href: 'https://peterponyu.github.io/MoCoO/',
    enabled: true,
  } satisfies BadgeConfig,
} as const;

export const ROUTES = [
  { href: '/methods', label: 'Install', number: '01', blurb: 'pip install mocoo or a source checkout.' },
  { href: '/results', label: 'API', number: '02', blurb: 'Fit and export helpers on the package.' },
  { href: '/evidence', label: 'Package', number: '03', blurb: 'PyPI and GitHub.' },
  { href: '/claims', label: 'Links', number: '04', blurb: 'Package index and repository.' },
] as const;
