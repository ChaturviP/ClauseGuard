import { Cell, Pie, PieChart, ResponsiveContainer, Tooltip } from "recharts";

const COLORS = { High: "#c25450", Medium: "#d9951f", Low: "#4a9a72" };

export default function RiskDistribution({ dist, total }) {
  const data = ["High", "Medium", "Low"].map((name) => ({ name, value: dist[name] }));
  const pct = (n) => (total ? Math.round((n / total) * 1000) / 10 : 0);

  return (
    <section className="block card" aria-labelledby="dist-title">
      <h2 id="dist-title" className="block-title">Risk distribution</h2>
      {total === 0 ? (
        <p className="muted">There are no classified clauses to chart.</p>
      ) : (
        <div className="dist">
          <div className="dist-chart" aria-hidden="true">
            <ResponsiveContainer width="100%" height="100%">
              <PieChart>
                <Pie data={data} dataKey="value" innerRadius="62%" outerRadius="92%" paddingAngle={2} stroke="none">
                  {data.map((d) => <Cell key={d.name} fill={COLORS[d.name]} />)}
                </Pie>
                <Tooltip formatter={(v, n) => [`${v} clauses (${pct(v)}%)`, `${n} risk`]} />
              </PieChart>
            </ResponsiveContainer>
            <div className="dist-center"><strong>{total}</strong><span className="muted small">classified</span></div>
          </div>
          <table className="dist-table">
            <thead>
              <tr><th scope="col">Level</th><th scope="col">Clauses</th><th scope="col">Share</th></tr>
            </thead>
            <tbody>
              {data.map((d) => (
                <tr key={d.name}>
                  <th scope="row"><span className="swatch" style={{ background: COLORS[d.name] }} />{d.name}</th>
                  <td>{d.value}</td>
                  <td>{pct(d.value)}%</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </section>
  );
}
