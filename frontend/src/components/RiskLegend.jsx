export default function RiskLegend() {
  const items = [
    ["high", "High risk"],
    ["medium", "Medium risk"],
    ["low", "Low risk"],
    ["none", "Not analyzed"],
  ];
  return (
    <ul className="legend" aria-label="Highlight legend">
      {items.map(([key, label]) => (
        <li key={key}><span className={`swatch swatch-${key}`} />{label}</li>
      ))}
    </ul>
  );
}
