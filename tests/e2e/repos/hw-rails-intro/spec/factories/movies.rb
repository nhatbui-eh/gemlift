FactoryBot.define do
  factory :movie do
    title { "The Matrix" }
    rating { "R" }
    description { "A sci-fi action film about a simulated reality." }
    release_date { Date.new(1999, 3, 31) }
  end
end
