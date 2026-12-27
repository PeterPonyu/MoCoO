import Link from 'next/link';
import PageShell from '@/components/PageShell';

export default function ClaimsPage() {
  return (
    <PageShell title="Links" kicker="Package mocoo" pageId="mocoo.pkg.limits">
      <p>
        <Link href="/" className="text-rust underline decoration-stone-300 underline-offset-4">
          Return to the package index
        </Link>
        .
      </p>
    </PageShell>
  );
}
