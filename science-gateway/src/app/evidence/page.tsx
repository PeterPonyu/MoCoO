import Link from 'next/link';
import PageShell from '@/components/PageShell';

export default function EvidencePage() {
  return (
    <PageShell title="Package" kicker="Package mocoo" pageId="mocoo.pkg.scope">
      <p>
        The package is available through the{' '}
        <Link href="/" className="text-rust underline decoration-stone-300 underline-offset-4">
          package index
        </Link>{' '}
        and the GitHub repository.
      </p>
    </PageShell>
  );
}
