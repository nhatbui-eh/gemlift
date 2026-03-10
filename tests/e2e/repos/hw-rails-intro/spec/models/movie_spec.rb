require 'rails_helper'

RSpec.describe Movie, type: :model do
  describe 'creation' do
    it 'can be created with valid attributes' do
      movie = Movie.create!(
        title: 'The Godfather',
        rating: 'R',
        description: 'A crime drama film.',
        release_date: Date.new(1972, 3, 24)
      )
      expect(movie).to be_persisted
    end

    it 'has the attributes that were saved' do
      movie = create(:movie, title: 'Inception', rating: 'PG-13')
      found = Movie.find(movie.id)
      expect(found.title).to eq('Inception')
      expect(found.rating).to eq('PG-13')
    end
  end

  describe 'all' do
    it 'returns all persisted movies' do
      create_list(:movie, 3)
      expect(Movie.all.count).to eq(3)
    end
  end
end
