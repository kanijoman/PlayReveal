/** The colour of a garment. */
export default function Swatch({ colour, title }: { colour: string; title: string }) {
  return <span title={title} className="inline-block w-6 h-6 rounded border border-gray-500 shrink-0" style={{ backgroundColor: colour }} />;
}
