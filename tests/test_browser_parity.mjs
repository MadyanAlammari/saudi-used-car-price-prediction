import fs from 'node:fs';
import assert from 'node:assert/strict';
import {fileURLToPath} from 'node:url';
import {predict, validate} from '../web/predict.mjs';
const root = new URL('../', import.meta.url);
const model = JSON.parse(fs.readFileSync(new URL('web/model.json', root), 'utf8'));
const fixtures = JSON.parse(fs.readFileSync(new URL('tests/inference_fixtures.json', root), 'utf8'));
let maximumAbsoluteDifference = 0;
for (const fixture of fixtures) {
  const result = predict(model, fixture.input);
  const difference = Math.abs(result - fixture.expected_SAR);
  maximumAbsoluteDifference = Math.max(maximumAbsoluteDifference, difference);
  assert.ok(difference <= Math.max(1, Math.abs(fixture.expected_SAR) * 0.00001), `Prediction mismatch: ${difference} SAR`);
}
assert.equal(validate(model, model.schema.example).length, 0);
assert.ok(validate(model, {...model.schema.example, Year: 2122}).length > 0);
assert.ok(validate(model, {...model.schema.example, Mileage: -1}).length > 0);
assert.ok(validate(model, {...model.schema.example, Engine_Size: ''}).length > 0);
assert.ok(validate(model, {...model.schema.example, Year: 2016.5}).length > 0);
const report = {fixtures: fixtures.length, maximum_absolute_difference_SAR: maximumAbsoluteDifference,
  relative_tolerance: 0.00001, absolute_tolerance_SAR: 1, validation_cases_passed: 5,
  meaning: 'Software prediction parity on fictional inputs, not a new generalization evaluation.'};
fs.writeFileSync(new URL('docs/browser_parity.json', root), JSON.stringify(report, null, 2));
console.log(report);
