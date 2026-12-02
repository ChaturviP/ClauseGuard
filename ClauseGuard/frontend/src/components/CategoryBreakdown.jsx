export default function CategoryBreakdown({ categories }) {
  const max = Math.max(1, ...categories.map(([, n]) => n));
  return (
    <section className="block card" aria-labelledby="cat-title">
      <h2 id="cat-title" className="block-title">Clause categories</h2>
      {categories.length === 0 ? (
        <p className="muted">The backend did not return categories for this document.</p>
      ) : (
        <ul className="bars">
          {categories.map(([name, count]) => (
            <li key={name}>
              <div className="bar-label"><span>{name}</span><strong>{count}</strong></div>
              <div className="bar-track"><span style={{ width: `${(count / max) * 100}%` }} /></div>
            </li>
          ))}
        </ul>
      )}
    </section>
  );
}
