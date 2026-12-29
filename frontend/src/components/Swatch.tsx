/** The colour of a garment. */
export default function Swatch({ colour, title }: { colour: string; title: string }) {
  return <span title={title} className="inline-block h-5 w-5 shrink-0 rounded-full border border-line shadow-sm" style={{ backgroundColor: colour }} />;
}
